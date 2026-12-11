# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""MASTER time-series dataset with market-context and raw-close channels.

Adapted from Qlib's MIT-licensed MASTER example and the exact local extension
used for the paper.  The returned sample layout is Alpha158, 63 market-context
features, raw close, and label.  The extra close is not normalized and is used
only to construct already-realized MRG returns.
"""

from __future__ import annotations

import copy
from typing import List, Union

import pandas as pd

from qlib.contrib.data.handler import check_transform_proc
from qlib.data.dataset import DatasetH, TSDatasetH, TSDataSampler
from qlib.data.dataset.handler import DataHandlerLP


MARKET_INDEXES = ("sh000300", "sh000903", "sh000905")
MARKET_WINDOWS = (5, 10, 20, 30, 60)


def market_feature_config(
    market_indexes: tuple[str, ...] = MARKET_INDEXES,
) -> tuple[list[str], list[str]]:
    """Return the MASTER market expressions in their paper-time order."""

    expressions: list[str] = []
    names: list[str] = []
    duplicate_indexes = len(set(market_indexes)) != len(market_indexes)
    for group_id, index in enumerate(market_indexes):
        group_expressions = [f'Mask($close/Ref($close,1)-1, "{index}")']
        for window in MARKET_WINDOWS:
            group_expressions.extend(
                [
                    f'Mask(Mean($close/Ref($close,1)-1,{window}), "{index}")',
                    f'Mask(Std($close/Ref($close,1)-1,{window}), "{index}")',
                    f'Mask(Mean($volume,{window})/$volume, "{index}")',
                    f'Mask(Std($volume,{window})/$volume, "{index}")',
                ]
            )
        expressions.extend(group_expressions)
        if duplicate_indexes:
            names.extend(f"{expr}__mkt{group_id}" for expr in group_expressions)
        else:
            names.extend(group_expressions)
    return expressions, names


class marketDataHandler(DataHandlerLP):
    """Market data handler from Qlib's MASTER benchmark."""

    def __init__(
        self,
        instruments="csi300",
        start_time=None,
        end_time=None,
        freq="day",
        infer_processors=None,
        learn_processors=None,
        fit_start_time=None,
        fit_end_time=None,
        process_type=DataHandlerLP.PTYPE_A,
        filter_pipe=None,
        inst_processors=None,
        market_indexes=None,
        **kwargs,
    ):
        market_indexes = tuple(market_indexes or MARKET_INDEXES)
        infer_processors = check_transform_proc(
            list(infer_processors or []), fit_start_time, fit_end_time
        )
        learn_processors = check_transform_proc(
            list(learn_processors or []), fit_start_time, fit_end_time
        )
        data_loader = {
            "class": "QlibDataLoader",
            "kwargs": {
                "config": {"feature": self.get_feature_config(market_indexes)},
                "filter_pipe": filter_pipe,
                "freq": freq,
                "inst_processors": inst_processors,
            },
        }
        super().__init__(
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            data_loader=data_loader,
            infer_processors=infer_processors,
            learn_processors=learn_processors,
            process_type=process_type,
            **kwargs,
        )

    @staticmethod
    def get_feature_config(market_indexes=None) -> tuple[list[str], list[str]]:
        return market_feature_config(tuple(market_indexes or MARKET_INDEXES))


class CloseDataHandler(DataHandlerLP):
    """Load one raw close feature without cross-sectional normalization."""

    def __init__(
        self,
        instruments="csi300",
        start_time=None,
        end_time=None,
        freq="day",
        infer_processors=None,
        learn_processors=None,
        fit_start_time=None,
        fit_end_time=None,
        process_type=DataHandlerLP.PTYPE_A,
        filter_pipe=None,
        inst_processors=None,
        **kwargs,
    ):
        infer_processors = check_transform_proc(
            list(infer_processors or []), fit_start_time, fit_end_time
        )
        learn_processors = check_transform_proc(
            list(learn_processors or []), fit_start_time, fit_end_time
        )
        data_loader = {
            "class": "QlibDataLoader",
            "kwargs": {
                "config": {"feature": self.get_feature_config()},
                "filter_pipe": filter_pipe,
                "freq": freq,
                "inst_processors": inst_processors,
            },
        }
        super().__init__(
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            data_loader=data_loader,
            infer_processors=infer_processors,
            learn_processors=learn_processors,
            process_type=process_type,
            **kwargs,
        )

    @staticmethod
    def get_feature_config() -> tuple[list[str], list[str]]:
        return ["$close"], ["$close"]


class MASTERTSDatasetH(TSDatasetH):
    """Join Alpha158, MASTER context, raw close, and label before sampling."""

    def __init__(
        self,
        market_data_handler_config: dict,
        close_data_handler_config: dict,
        **kwargs,
    ):
        super().__init__(**kwargs)
        market_handler = marketDataHandler(**market_data_handler_config)
        self.market_dataset = DatasetH(market_handler, segments=self.segments)
        close_handler = CloseDataHandler(**close_data_handler_config)
        self.close_dataset = DatasetH(close_handler, segments=self.segments)

    def get_market_information(
        self, slc: slice
    ) -> Union[List[pd.DataFrame], pd.DataFrame]:
        return self.market_dataset.prepare(slc)

    def get_close_information(self, slc: slice):
        return self.close_dataset.prepare(slc)

    def _prepare_seg(self, slc: slice, **kwargs) -> TSDataSampler:
        dtype = kwargs.pop("dtype", None)
        if not isinstance(slc, slice):
            slc = slice(*slc)
        start, end = slc.start, slc.stop
        flt_col = kwargs.pop("flt_col", None)
        ext_slice = self._extend_slice(slc, self.cal, self.step_len)
        only_label = kwargs.pop("only_label", False)
        data = super(TSDatasetH, self)._prepare_seg(ext_slice, **kwargs)

        if not only_label:
            market_data = self.get_market_information(ext_slice)
            market_columns = pd.MultiIndex.from_tuples(
                [("feature", feature) for feature in market_data.columns]
            )
            market_data = pd.DataFrame(
                market_data.values, columns=market_columns, index=market_data.index
            )
            close_data = self.get_close_information(ext_slice)
            close_columns = pd.MultiIndex.from_tuples([("feature", "close")])
            close_data = pd.DataFrame(
                close_data.values, columns=close_columns, index=close_data.index
            )
            data = (
                data.iloc[:, :-1]
                .join(market_data)
                .join(close_data)
                .join(data.iloc[:, -1])
            )

        flt_kwargs = copy.deepcopy(kwargs)
        if flt_col is not None:
            flt_kwargs["col_set"] = flt_col
            flt_data = super()._prepare_seg(ext_slice, **flt_kwargs)
            assert len(flt_data.columns) == 1
        else:
            flt_data = None

        return TSDataSampler(
            data=data,
            start=start,
            end=end,
            step_len=self.step_len,
            dtype=dtype,
            flt_data=flt_data,
            fillna_type="ffill+bfill",
        )
