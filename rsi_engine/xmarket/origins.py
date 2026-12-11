"""Cross-market confirmatory study: universes, the nine forward origins and their blocks (XMARKET_PREREG_v1, section 2).

Origin Y<year> has the structure of the A' pilot origins (rsi_engine/aprime/origins.py): P_fit from FIT_FIRST to June 30
of year-1, P_stop July to December of year-1, TEST the calendar year; Y2022, Y2023 and Y2024 are the pilot's T1, T2 and
T3 (Y2024 keeps T3's EXT block, 2025H1).  blocks() applies the pilot's rule unchanged: a day belongs to a block only if
the last trading day its five-session label uses lies before the first day of the next block, and the last block ends
where its labels stay inside its own month range.  test_origins.py checks that Y2022-Y2024 reproduce aprime.origins
T1-T3 on the same calendar.  Pure metadata: reads only the calendar.  rsi_engine/aprime is not modified.

CONFIRMATORY lists the confirmatory evaluation years (prereg section 2): CSI800 Y2016-Y2022 only.  DESCRIPTIVE lists
CSI300 Y2016-Y2021, analysed the same way but as an exposed, descriptive consistency check: before this study the
authors had computed test-period IC on CSI300 in 2017-2023 (gru测试.ipynb, SpecPilot A/B) and the MASTER replication
decomposed the noise on 2020H2, a source of H1 (author decision 2026-12-07).  The other years are development data.
The study has two universes, CSI300 and CSI800 (D1 as revised on 2026-12-07); no third universe is defined.
"""
from __future__ import annotations

import json
from pathlib import Path

if __package__:
    from rsi_engine.aprime import origins as A
    from rsi_engine.specpilot.data_contract import label_end, read_calendar
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from rsi_engine.aprime import origins as A
    from rsi_engine.specpilot.data_contract import label_end, read_calendar

PROVIDER, HORIZON, LOOKBACK, FIT_FIRST, DEV_LAST, LABEL, ORDER = (
    A.PROVIDER, A.HORIZON, A.LOOKBACK, A.FIT_FIRST, A.DEV_LAST, A.LABEL, A.ORDER)
UNIVERSES = ("csi300", "csi800")
YEARS = tuple(range(2016, 2025))
SEEDS = (0, 1, 2023)
LEGACY = {"Y2022": "T1", "Y2023": "T2", "Y2024": "T3"}  # the pilot's names for the same CSI300 origins
# CSI800 Y2023 is a development year: the learning rates and CSI800's down_count were chosen on the 2023H2
# validation IC (configs/paper_final_hyperparameters.yaml, development_search), which lies inside Y2023's TEST.
CONFIRMATORY = {"csi800": tuple("Y%d" % y for y in range(2016, 2023))}
DESCRIPTIVE = {"csi300": tuple("Y%d" % y for y in range(2016, 2022))}  # exposed before the study; see the docstring
# CMR-Net's market-specific structure (configs/paper_final_hyperparameters.yaml, market_specific_cmr); every bundle's
# parent recipe carries its universe's values, because struct_lib builds CMR-Net from the recipe.
CMR_STRUCTURE = {"csi300": {"down_count": 1, "delays": [1, 5]}, "csi800": {"down_count": 2, "delays": [1, 3, 5]}}
REUSED_MODELS = ("gru", "master", "cmrnet")  # pilot runs reused on CSI300 Y2022-Y2024 (prereg section 4)
PILOT_BUNDLES = Path("/data/rsi_export/aprime")
BUNDLES = Path("/data/rsi_export/xmarket")


def _spec(year):
    spec = {"P_fit": (FIT_FIRST, "%d-06-30" % (year - 1)), "P_stop": ("%d-07-01" % (year - 1), "%d-12-31" % (year - 1)),
            "TEST": ("%d-01-01" % year, "%d-12-31" % year)}
    if year == 2024:
        spec["EXT"] = A.ORIGINS["T3"]["EXT"]
    return spec


ORIGINS = {"Y%d" % y: _spec(y) for y in YEARS}


def blocks(origin, calendar):
    """{block: {"first", "last", "days", "dates", "last_label_day", "dropped_tail"}}; the rule of aprime.origins.blocks."""
    spec = ORIGINS[origin]
    names = [n for n in ORDER if n in spec]
    out = {}
    for i, name in enumerate(names):
        lo, hi = spec[name]
        days = [d for d in calendar if lo <= d <= hi]
        if not days:
            raise ValueError("empty block %s/%s" % (origin, name))
        bound = spec[names[i + 1]][0] if i + 1 < len(names) else None
        later = [d for d in calendar if (d >= bound if bound else d > hi)]
        nxt = later[0] if later else None
        limit = (lambda e: e < nxt) if nxt else (lambda e: e <= DEV_LAST)
        kept = []
        for d in days:
            try:
                e = label_end(calendar, d, HORIZON)
            except Exception:
                break
            if not limit(e):
                break
            kept.append(d)
        if not kept:
            raise ValueError("no usable day in %s/%s" % (origin, name))
        out[name] = {"first": kept[0], "last": kept[-1], "days": len(kept), "dates": kept,
                     "last_label_day": label_end(calendar, kept[-1], HORIZON), "dropped_tail": days[len(kept):]}
    return out


def handler_start(origin, calendar):
    pos = calendar.index(blocks(origin, calendar)["P_fit"]["first"]) - LOOKBACK + 1
    if pos < 0:
        raise ValueError("provider lacks lookback history before P_fit")
    return calendar[pos]


def bundle_dir(universe, origin):
    """Data bundle of one cell; the CSI300 pilot origins keep their existing bundles, so pilot runs stay comparable."""
    if universe not in UNIVERSES or origin not in ORIGINS:
        raise ValueError("unknown cell %s/%s" % (universe, origin))
    if universe == "csi300" and origin in LEGACY:
        return PILOT_BUNDLES / LEGACY[origin]
    return BUNDLES / universe / origin


def reused(universe, origin, model, seed):
    """True if this run is taken from the pilot (rsi_runs/aprime/pilot_001/<model>/<T>/seed_<seed>) and not retrained."""
    return universe == "csi300" and origin in LEGACY and model in REUSED_MODELS and seed in SEEDS


if __name__ == "__main__":
    cal = read_calendar(PROVIDER / "calendars/day.txt")
    for o in ORIGINS:
        b = blocks(o, cal)
        print(o, json.dumps({k: {x: v[x] for x in ("first", "last", "days", "last_label_day")} | {"dropped": len(v["dropped_tail"])}
                             for k, v in b.items()}))
