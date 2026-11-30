"""Scoring core of the VHRM forward task (hidden). Relative L2 error per case and quantity over the ring:
  e[c, q] = ||q_pred - q_ref||_2 / ||q_ref||_2 x 100 %   at the 400 reference angles of case c, q in (u_r, u_t, N, M)
  score   = -mean over the 45 cases and 4 quantities of log10(e / 1 %)   (higher is better; 0 = geometric-mean error 1 %)
  nl_<q>  = -mean over the cases of log10(e[c, q] / 1 %)
Prediction file: case, theta_deg, u_r, u_t, N, M (mm, mm, MN/m, MN m/m), one row per (case, angle) of the data view;
rows are matched on (case, theta rounded to 1e-3 deg); a missing pair or a non-finite value gives no score."""
import os

import numpy as np
import pandas as pd

# found relative to this package so the same file works wherever the repository is copied
REF = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "dataset", "pinn_vhrm",
                                   "reference.csv"))
Q = ["u_r", "u_t", "N", "M"]


def load_ref(path=REF):
    r = pd.read_csv(path)
    r["key"] = r.theta_deg.round(3)
    return r


def score_pred(ref, pred):
    """pred: DataFrame. Returns (scores dict or None, details dict, per-case error table in % or None)."""
    need = {"case", "theta_deg", *Q}
    if pred is None or not need.issubset(pred.columns):
        return None, {"reason": "missing columns"}, None
    p = pred[list(need)].copy()
    p["case"] = p.case.astype(str)
    p["key"] = pd.to_numeric(p.theta_deg, errors="coerce").round(3)
    for q in Q:
        p[q] = pd.to_numeric(p[q], errors="coerce")
    p = p.drop_duplicates(["case", "key"])
    m = ref.merge(p, on=["case", "key"], how="left", suffixes=("", "_p"))
    miss = int(m[[f"{q}_p" for q in Q]].isna().any(axis=1).sum())
    if miss or not np.isfinite(m[[f"{q}_p" for q in Q]].to_numpy()).all():
        return None, {"reason": f"{miss} reference points without a finite prediction"}, None
    err = {}
    for c, g in m.groupby("case"):
        err[c] = {q: float(np.linalg.norm(g[f"{q}_p"] - g[q]) / np.linalg.norm(g[q]) * 100) for q in Q}
    E = pd.DataFrame(err).T[Q]
    if (E <= 0).any().any():
        return None, {"reason": "zero error (copied reference?)"}, None
    nl = -np.log10(E)
    sc = {"score": float(nl.to_numpy().mean()), **{f"nl_{q}": float(nl[q].mean()) for q in Q}}
    det = {"median_err_pct": {q: float(E[q].median()) for q in Q}, "max_err_pct": {q: float(E[q].max()) for q in Q},
           "n_cases": int(len(E))}
    return sc, det, E
