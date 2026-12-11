"""Checks of rsi_engine/xmarket/origins.py and lgbm_rule.py on a synthetic weekday calendar; no data, no model.
Usage: python -m rsi_engine.xmarket.test_origins
"""
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from rsi_engine.aprime import origins as A
from rsi_engine.specpilot.data_contract import label_end
from rsi_engine.xmarket import lgbm_rule, origins as O
from rsi_engine.xmarket.run_queue import plan


def weekdays(first, last):
    d, out = date.fromisoformat(first), []
    while d <= date.fromisoformat(last):
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def test_legacy_origins_equal_the_pilot():
    cal = weekdays("2009-11-02", A.DEV_LAST)  # like the development provider: ends on DEV_LAST
    for new, old in O.LEGACY.items():
        assert O.ORIGINS[new] == A.ORIGINS[old], new
        assert O.blocks(new, cal) == A.blocks(old, cal), new
        assert O.handler_start(new, cal) == A.handler_start(old, cal), new


def test_blocks_are_purged_and_ordered():
    cal = weekdays("2009-11-02", A.DEV_LAST)
    assert list(O.ORIGINS) == ["Y%d" % y for y in range(2016, 2025)]
    for o in O.ORIGINS:
        b = O.blocks(o, cal)
        names = [n for n in O.ORDER if n in b]
        assert names[:3] == ["P_fit", "P_stop", "TEST"] and ("EXT" in b) == (o == "Y2024")
        for prev, nxt in zip(names, names[1:]):
            assert b[prev]["last_label_day"] < b[nxt]["first"], (o, prev)  # no label crosses a block boundary
        year = o[1:]
        assert b["TEST"]["first"][:4] == year and b["TEST"]["last_label_day"][:4] == year, o
        assert b["P_fit"]["first"] == O.FIT_FIRST and b["P_stop"]["first"][:4] == str(int(year) - 1)
        assert all(label_end(cal, d, O.HORIZON) <= O.DEV_LAST for n in names for d in b[n]["dates"])
        assert cal.index(b["P_fit"]["first"]) - cal.index(O.handler_start(o, cal)) == O.LOOKBACK - 1


def test_cells_and_reuse():
    assert O.bundle_dir("csi300", "Y2022") == O.PILOT_BUNDLES / "T1"
    assert O.bundle_dir("csi300", "Y2016") == O.BUNDLES / "csi300" / "Y2016"
    assert O.bundle_dir("csi800", "Y2024") == O.BUNDLES / "csi800" / "Y2024"
    # 2026-12-07: CSI800 is the only confirmatory universe; CSI300's Y2017-Y2021 were exposed before the study, so its
    # non-pilot years are a descriptive tier.  CSI800 Y2023 is development (hyperparameters chosen on 2023H2).
    assert O.CONFIRMATORY == {"csi800": tuple("Y%d" % y for y in range(2016, 2023))}
    assert O.DESCRIPTIVE == {"csi300": tuple("Y%d" % y for y in range(2016, 2022))}
    assert set(O.DESCRIPTIVE["csi300"]).isdisjoint(O.LEGACY)
    models = ("lgbm", "gru", "master", "cmrnet")
    full = len(models) * len(O.ORIGINS) * len(O.SEEDS)
    assert len(plan("csi800", list(O.ORIGINS), models, O.SEEDS)) == full
    p300 = plan("csi300", list(O.ORIGINS), models, O.SEEDS)
    assert len(p300) == full - 27  # GRU, MASTER, CMR-Net on Y2022-Y2024 come from the pilot; LightGBM is retrained
    assert all(not (m in O.REUSED_MODELS and o in O.LEGACY) for m, o, _ in p300)
    assert [o for _, o, _ in p300] == sorted(o for _, o, _ in p300)  # origin order


def test_settings_follow_the_paper_file():
    import yaml
    root = Path(__file__).resolve().parents[2]
    hyper = yaml.safe_load((root / "configs/paper_final_hyperparameters.yaml").read_text())
    for universe, structure in O.CMR_STRUCTURE.items():
        assert hyper["market_specific_cmr"][universe] == structure, universe
    assert set(O.CMR_STRUCTURE) == set(O.UNIVERSES)
    names = {"timemixer": "TimeMixer", "itransformer": "iTransformer", "duet": "DUET", "lift": "LIFT"}
    for name in names.values():  # what model_job.install_paper_model reads
        assert hyper["models"][name]["learning_rate"] == hyper["development_search"]["learning_rate"]["selected"][name]
        assert (root / hyper["models"][name]["source"].rsplit(".", 1)[0].replace(".", "/")).with_suffix(".py").exists()
    from rsi_engine.xmarket.run_queue import MAIN_MODELS, MODELS, SENSITIVITY_MODELS
    assert set(names) < set(MAIN_MODELS) and len(MAIN_MODELS) == 8 and MODELS == MAIN_MODELS + SENSITIVITY_MODELS
    assert all(m.startswith("lgbm") for m in SENSITIVITY_MODELS)  # the queue runs every lgbm* arm on CPU
    full = len(MAIN_MODELS) * len(O.ORIGINS) * len(O.SEEDS)
    assert len(plan("csi300", list(O.ORIGINS), MAIN_MODELS, O.SEEDS)) == full - 27 == 189
    assert len(plan("csi800", list(O.ORIGINS), MAIN_MODELS, O.SEEDS)) == full == 216
    assert len(plan("csi300", list(O.ORIGINS), SENSITIVITY_MODELS, O.SEEDS)) == 54  # never reused from the pilot


def test_label_rules():
    rng = np.random.default_rng(0)
    y = rng.normal(size=400)
    y[[3, 250]] = np.nan
    groups = [("d1", np.arange(0, 200)), ("d2", np.arange(200, 400))]
    keep, t = lgbm_rule.fit_targets(y, groups, "official")
    assert keep.sum() == 398 and not keep[3] and not keep[250]
    for _, pos in groups:
        v = t[pos][keep[pos]]
        assert abs(v.mean()) < 1e-12 and abs(v.std(ddof=1) - 1) < 1e-6
    keep_p, t_p = lgbm_rule.fit_targets(y, groups, "pilot")
    k = int(0.025 * 199)
    assert keep_p.sum() == 2 * (199 - 2 * k)
    for _, pos in groups:
        f = pos[np.isfinite(y[pos])]
        order = f[np.argsort(y[f], kind="stable")]
        assert not keep_p[order[:k]].any() and not keep_p[order[len(order) - k:]].any() and keep_p[order[k:len(order) - k]].all()
    # on all-finite labels the pilot rule equals the pilot's own code path (aprime.model_job.run_lgbm)
    z = rng.normal(size=300)
    pos = np.arange(300)
    kk = int(0.025 * 300)
    sel = pos[np.argsort(z, kind="stable")[kk:300 - kk]]
    keep_ref, t_ref = np.zeros(300, bool), np.zeros(300)
    keep_ref[sel], t_ref[sel] = True, (z[sel] - z[sel].mean()) / (z[sel].std(ddof=1) + 1e-8)
    keep_n, t_n = lgbm_rule.fit_targets(z, [("d", pos)], "pilot")
    assert np.array_equal(keep_n, keep_ref) and np.array_equal(t_n, t_ref)
    assert np.array_equal(lgbm_rule.valid_targets(y, groups)[1], t)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
