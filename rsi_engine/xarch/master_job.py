"""Second-predictor replication (MASTER): one train / probes / infer job with the frozen v3 harness recipe.

The only change from struct_job.py is the parent network: MASTER (Li et al., AAAI 2024; repository src/master.py,
CSI300 settings of main.py: d_feat 158, d_model 256, t_nhead 4, s_nhead 2, dropout 0.5, gate 158:221, beta 5) takes
the place of CMR-Net.  Everything else is struct_lib unchanged: data blocks, label trimming, Adam at the recipe rate,
gradient clipping, P_stop checkpoint selection, deterministic numerics, the edit checks, and the recipe variants
(E3S_TRAIN_VARIANT).  struct_lib.make_model imports its parent from src.DownGate_static; a shim module answers that
import with MASTER, so the frozen edit checks run unchanged.  Trusted, researcher-written candidates only (host).
Usage: python master_job.py {train,probes,infer} --cand c.py --seed S --out DIR [--tf-days empty.json]
"""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import types

os.environ.setdefault("E3S_DATA", "/data/rsi_export/e3_struct_v3/evaluator")
os.environ.setdefault("E3S_PAPER", "/data/rsi_export/e3_struct/paper")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rsi_engine/e3"))
import struct_lib as S
import struct_job as J

MASTER_SRC = ROOT / "src/master.py"
MASTER_CFG = dict(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                  gate_input_start_index=158, gate_input_end_index=221, beta=5)


def install_master():
    S.paper_imports()  # PAPER on sys.path: base_model.SequenceModel for src/master.py
    spec = importlib.util.spec_from_file_location("master_src", MASTER_SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    shim = types.ModuleType("src.DownGate_static")
    shim.DownGate_static = lambda d_model, down_count, delay_lst: mod.MASTER(**MASTER_CFG)
    sys.modules["src.DownGate_static"] = shim


if __name__ == "__main__":
    install_master()
    if os.environ.get("XARCH_FIT_CACHE") == "1":  # shared P_fit batches (fit_cache.py); same values, faster steps
        import fit_cache
        fit_cache.install()
    print({"parent": "MASTER", "master_src_sha256": hashlib.sha256(MASTER_SRC.read_bytes()).hexdigest(), **MASTER_CFG},
          flush=True)
    J.main()
