"""Direction A' pilot: the three forward origins and their blocks (Recap docs/aprime/PILOT_PREREG_v1_20261113.md, section 2).

Month ranges are fixed here; trading days come from the provider calendar.  A day belongs to a block only if the last
trading day its five-session label uses lies before the first day of the next block of the same origin, so no label
crosses a boundary (the trailing days of P_fit and P_stop are dropped).  The last block of an origin ends where its
labels stay inside its own month range, so the three evaluation years are purged alike; EXT ends inside the development
provider (last label day <= DEV_LAST).  Pure metadata: reads only the calendar.
"""
from __future__ import annotations

import json
from pathlib import Path

if __package__:
    from rsi_engine.specpilot.data_contract import label_end, read_calendar
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from rsi_engine.specpilot.data_contract import label_end, read_calendar

PROVIDER = Path("/data/MASTER_copy/rsi_runs/specpilot_v2_data/provider_v3")
HORIZON = 5
LOOKBACK = 20
FIT_FIRST = "2010-01-04"
DEV_LAST = "2025-06-30"  # last day of the development provider; 2025-07 onward is the consumed sealed period
LABEL = "Ref($close, -5) / Ref($close, -1) - 1"

ORIGINS = {
    "T1": {"P_fit": (FIT_FIRST, "2021-06-30"), "P_stop": ("2021-07-01", "2021-12-31"), "TEST": ("2022-01-01", "2022-12-31")},
    "T2": {"P_fit": (FIT_FIRST, "2022-06-30"), "P_stop": ("2022-07-01", "2022-12-31"), "TEST": ("2023-01-01", "2023-12-31")},
    "T3": {"P_fit": (FIT_FIRST, "2023-06-30"), "P_stop": ("2023-07-01", "2023-12-31"), "TEST": ("2024-01-01", "2024-12-31"),
           "EXT": ("2025-01-01", "2025-06-30")},
}
ORDER = ("P_fit", "P_stop", "TEST", "EXT")


def blocks(origin, calendar):
    """{block: {"first", "last", "days", "dates", "last_label_day", "dropped_tail"}} for one origin."""
    spec = ORIGINS[origin]
    names = [n for n in ORDER if n in spec]
    out = {}
    for i, name in enumerate(names):
        lo, hi = spec[name]
        days = [d for d in calendar if lo <= d <= hi]
        if not days:
            raise ValueError("empty block %s/%s" % (origin, name))
        # the next block's first day; after the last block, the first trading day after its month range, so that every
        # evaluation year keeps its labels inside the year (the provider ends on DEV_LAST)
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
        out[name] = {"first": kept[0], "last": kept[-1], "days": len(kept), "dates": kept,
                     "last_label_day": label_end(calendar, kept[-1], HORIZON), "dropped_tail": days[len(kept):]}
    return out


def handler_start(origin, calendar):
    pos = calendar.index(blocks(origin, calendar)["P_fit"]["first"]) - LOOKBACK + 1
    if pos < 0:
        raise ValueError("provider lacks lookback history before P_fit")
    return calendar[pos]


if __name__ == "__main__":
    cal = read_calendar(PROVIDER / "calendars/day.txt")
    for o in ORIGINS:
        b = blocks(o, cal)
        print(o, json.dumps({k: {x: v[x] for x in ("first", "last", "days", "last_label_day")} | {"dropped": len(v["dropped_tail"])}
                             for k, v in b.items()}))
