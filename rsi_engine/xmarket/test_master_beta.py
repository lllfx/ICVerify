"""Post-hoc MASTER gate-temperature check: master_job reads beta from MASTER_BETA, default 5 (the frozen setting).
Usage: python -m rsi_engine.xmarket.test_master_beta"""
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xarch"))


def load(beta=None):
    if beta is None:
        os.environ.pop("MASTER_BETA", None)
    else:
        os.environ["MASTER_BETA"] = beta
    sys.modules.pop("master_job", None)
    return importlib.import_module("master_job")


def main():
    assert load().MASTER_CFG["beta"] == 5
    assert load("2").MASTER_CFG["beta"] == 2
    cfg = load().MASTER_CFG
    assert cfg == dict(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                       gate_input_start_index=158, gate_input_end_index=221, beta=5), cfg
    print("all checks passed")


if __name__ == "__main__":
    main()
