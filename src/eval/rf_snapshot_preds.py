"""RF probabilities in snapshot order (so they align with the graph edges used by the simulator)."""
import joblib
import numpy as np
import pandas as pd
import torch

from src.attacker.perturb import CONTROLLABLE
from src.eval.evasion import inv

blob = torch.load("data/processed/snapshots.pt", weights_only=False)
snaps = sorted(blob["snapshots"], key=lambda g: g["t"])
meta = blob["meta"]
feats, mu, sd = meta["edge_feats"], meta["mu"], meta["sd"]
col = {c: i for i, c in enumerate(feats)}
ci = [col[c] for c in CONTROLLABLE]
rf = joblib.load("results/rf.joblib")
for split in ["val", "test"]:
    gs = [g for g in snaps if g["split"] == split]
    Z = np.concatenate([g["edge_attr"].numpy() for g in gs])
    y = np.concatenate([g["y"].numpy() for g in gs])
    R = inv(Z.astype(np.float64) * sd + mu)
    R[:, ci] = np.clip(R[:, ci], 0, None)
    p = rf.predict_proba(pd.DataFrame(R, columns=feats))[:, 1]
    np.savez_compressed(f"results/preds/rf_snap_{split}.npz", y=y, p=p.astype(np.float32))
    print(split, len(y))