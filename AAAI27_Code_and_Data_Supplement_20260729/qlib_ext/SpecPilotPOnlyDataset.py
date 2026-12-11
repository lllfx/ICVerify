"""P-only training endpoints with label-independent inference feature history."""
from __future__ import annotations

import pandas as pd

from qlib.data.dataset import DatasetH, TSDataSampler
from qlib.data.dataset.handler import DataHandlerLP
from qlib_ext.MASTERTSDatasetH_close import MASTERTSDatasetH


class SpecPilotPOnlyDataset(MASTERTSDatasetH):
    """Use DK_L only to select endpoints; never delete DK_I history rows.

    This deliberately supports only DropnaLabel in the learning pipeline.
    Other learning transforms require a separately specified history policy.
    DK_I inference retains the original full-cross-section implementation.
    """

    def _prepare_seg(self, slc, **kwargs):
        if kwargs.get("data_key", DataHandlerLP.DK_I) != DataHandlerLP.DK_L:
            return super()._prepare_seg(slc, **kwargs)
        if [type(p).__name__ for p in self.handler.learn_processors] != ["DropnaLabel"]:
            raise ValueError("P-only endpoint filtering requires exactly DropnaLabel")
        dtype = kwargs.pop("dtype", None)
        flt_col = kwargs.pop("flt_col", None)
        if kwargs.pop("only_label", False):
            raise ValueError("P-only learning sampler requires features and label")
        if kwargs.get("col_set") != ["feature", "label"]:
            raise ValueError("P-only learning sampler requires feature/label column groups")
        if not isinstance(slc, slice):
            slc = slice(*slc)
        ext_slice = self._extend_slice(slc, self.cal, self.step_len)
        learned = DatasetH._prepare_seg(self, ext_slice, **kwargs)
        infer_kwargs = dict(kwargs, data_key=DataHandlerLP.DK_I)
        data = DatasetH._prepare_seg(self, ext_slice, **infer_kwargs)
        endpoint_filter = pd.Series(data.index.isin(learned.index), index=data.index)

        market = self.get_market_information(ext_slice)
        market = pd.DataFrame(
            market.values, index=market.index,
            columns=pd.MultiIndex.from_tuples([("feature", f) for f in market.columns]),
        )
        close = self.get_close_information(ext_slice)
        close = pd.DataFrame(
            close.values, index=close.index,
            columns=pd.MultiIndex.from_tuples([("feature", "close")]),
        )
        data = data.iloc[:, :-1].join(market).join(close).join(data.iloc[:, -1])
        if flt_col is not None:
            filtered = DatasetH._prepare_seg(self, ext_slice, **dict(kwargs, col_set=flt_col))
            if len(filtered.columns) != 1:
                raise ValueError("Endpoint filter must have exactly one column")
            endpoint_filter &= filtered.iloc[:, 0].reindex(data.index).fillna(False).astype(bool)
        return TSDataSampler(
            data=data, start=slc.start, end=slc.stop, step_len=self.step_len,
            dtype=dtype, flt_data=endpoint_filter, fillna_type="ffill+bfill",
        )
