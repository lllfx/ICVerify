"""Checks of the public-data replication scripts (XMARKET_PREREG_v1, addendum P) on synthetic result.json files.

1. probe_compare: a model arm is unaffected only if, in every probe cell, its selected state hash(es), its P_stop
   daily IC and its time-forcing pass equal the main-study run; MASTER compares both selection rules; the main-study
   run of a reused pilot cell is read from the pilot directory.  TEST scores are never read (written as a string).
2. assemble_runs: affected models link to the replication runs, unaffected ones to the main-study runs, including the
   pilot runs, in the layout analyze.Config.path uses when nothing is reused.
3. compare_pubdata.judge: P1 (same case), P2 (same CSI800 H1-H3), P3 (|family-1 change| <= 0.001 and same state).
Usage: python -m rsi_engine.xmarket.test_pubdata
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

from rsi_engine.xmarket import assemble_runs as AS, compare_pubdata as CP, probe_compare as PC

ARMS = ("lgbm", "gru", "master")


def write(path, model, seed, state="s", pstop=(0.1, 0.2), tf=True):
    rules = {"orig": "o", "ic": "i"} if model == "master" else {"main": ""}
    body = {}
    for rule, tag in rules.items():
        sel = {"state_sha256": state + tag}
        r = {"selection": sel, "scores": {"P_stop": {"daily_ic": list(pstop), "mean_ic": 0.15}, "TEST": "NOT TO BE READ"}}
        if model == "master":
            if rule == "orig":
                sel["time_forcing"] = {"passed": tf}
        else:
            r["time_forcing"] = {"passed": tf}
        body[rule] = r
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": model, "seed": seed, "rules": body}))


def check_probe():
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        cells = (("csi800", "Y2016"), ("csi300", "Y2022"))
        for u, o in cells:
            for m in ARMS:
                main = PC.main_path(t / "formal", t / "pilot", u, m, o, 0)
                write(main, m, 0)
                write(t / "probe" / u / m / o / "seed_0" / "result.json", m, 0,
                      state="s" if m != "master" else ("s" if u == "csi800" else "x"))
        assert PC.main_path(t / "formal", t / "pilot", "csi300", "gru", "Y2022", 0) == t / "pilot/gru/T1/seed_0/result.json"
        assert PC.main_path(t / "formal", t / "pilot", "csi300", "lgbm", "Y2022", 0) == t / "formal/csi300/lgbm/Y2022/seed_0/result.json"
        res = PC.classify(t / "probe", t / "formal", t / "pilot", ARMS, cells)
        assert res["affected"] == ["master"] and res["unaffected"] == ["lgbm", "gru"], res
        write(t / "probe/csi800/gru/Y2016/seed_0/result.json", "gru", 0, pstop=(0.1, 0.2000001))
        assert "gru" in PC.classify(t / "probe", t / "formal", t / "pilot", ARMS, cells)["affected"]
        write(t / "probe/csi800/gru/Y2016/seed_0/result.json", "gru", 0, tf=False)
        r = PC.classify(t / "probe", t / "formal", t / "pilot", ARMS, cells)
        assert "gru" in r["affected"] and r["time_forcing_failures"] == ["csi800/gru/Y2016"], r


def check_state_key():
    """CMR-Net records its state hash as selected_state_sha256."""
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "r.json"
        f.write_text(json.dumps({"model": "cmrnet", "seed": 0, "rules": {"main": {
            "selection": {"selected_state_sha256": "abc"}, "scores": {"P_stop": {"daily_ic": [0.1]}, "TEST": "x"},
            "time_forcing": {"passed": True}}}}))
        assert PC.fingerprint(f, "cmrnet")[0] == {"main": "abc"}


def check_assemble():
    """Two trees in the main study's layout: formal cells under formal/, reused pilot cells under pilot/<model>/<T>/."""
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        for name in ("formal", "pilot", "pub"):
            (t / name).mkdir()
        n = AS.assemble(t / "formal", t / "pilot", t / "pub", ("master",), t / "out",
                        universes=("csi300",), origins=("Y2021", "Y2022"), seeds=(0,), models=("lgbm", "gru", "master"))
        assert n == 6, n
        r = lambda p: p.resolve(strict=False)
        assert r(t / "out/pilot/gru/T1/seed_0/result.json") == r(t / "pilot/gru/T1/seed_0/result.json")
        assert r(t / "out/formal/csi300/gru/Y2021/seed_0/result.json") == r(t / "formal/csi300/gru/Y2021/seed_0/result.json")
        assert r(t / "out/pilot/master/T1/seed_0/result.json") == r(t / "pub/csi300/master/Y2022/seed_0/result.json")
        assert r(t / "out/formal/csi300/lgbm/Y2022/seed_0/result.json") == r(t / "formal/csi300/lgbm/Y2022/seed_0/result.json")
        assert not (t / "out/formal/csi300/gru/Y2022").exists()


def check_judge():
    def v(case="B", h=(True, True, True), f1="inconclusive"):
        return {"case": {"case": case}, "H1": {"csi800": h[0]}, "H2": {"csi800": h[1]}, "H3": {"csi800": h[2]},
                "family_1": {"csi800": f1}}
    ok = CP.judge(v(), v(), 0.0036, 0.0040)
    assert ok == {"P1": True, "P2": True, "P3": True, "replicated": True}, ok
    assert CP.judge(v(), v(), 0.0036, 0.0047)["P3"] is False  # change 0.0011 > 0.001
    assert CP.judge(v(), v(f1="better"), 0.0036, 0.0040)["P3"] is False  # state changed
    assert CP.judge(v(), v(case="A"), 0.0036, 0.0036)["P1"] is False
    r = CP.judge(v(), v(h=(True, False, True)), 0.0036, 0.0036)
    assert r["P2"] is False and r["replicated"] is False


def main():
    check_probe()
    check_state_key()
    check_assemble()
    check_judge()
    print("all checks passed")


if __name__ == "__main__":
    main()
