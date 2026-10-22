#!/usr/bin/env python3
"""
metrics.py

Scores shared by stages 05 (evaluation) and 06 (backtest): probabilistic
metrics for a forecast, skill relative to a reference forecast, and
week-block bootstrap confidence intervals.

  probabilistic_metrics  ROC-AUC, PR-AUC, Brier, log-loss (+ rates, counts)
  skill_vs_reference     Brier skill score, information gain (per row and
                         per positive event, CSEP-style), PR-AUC lift
  block_bootstrap        percentile CIs by resampling whole weeks (rows in
                         the same week share earthquake sequences, so a
                         row-level bootstrap would be over-confident), also
                         for the DIFFERENCE between a forecast and a reference
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

EPS = 1e-6


def probabilistic_metrics(y, p):
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    two_classes = len(np.unique(y)) > 1
    return {
        "roc_auc": float(roc_auc_score(y, p)) if two_classes else None,
        "pr_auc": float(average_precision_score(y, p)) if two_classes else None,
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "mean_predicted": float(p.mean()),
        "positive_rate": float(y.mean()),
        "n": int(len(y)),
        "n_positive": int(y.sum()),
    }


def skill_vs_reference(m, ref):
    """Skill of metrics dict `m` relative to reference metrics dict `ref`
    (both from probabilistic_metrics on the same rows).
      brier_skill_score  = 1 - Brier/Brier_ref   (>0 = better than reference)
      info_gain_per_row  = logloss_ref - logloss (nats; >0 = better)
      info_gain_per_event= the same total log-likelihood gain divided by the
                           number of positive rows - the CSEP-style
                           "information gain per earthquake"
      pr_auc_lift        = PR-AUC / PR-AUC_ref"""
    gain_total = (ref["log_loss"] - m["log_loss"]) * m["n"]
    return {
        "brier_skill_score": 1 - m["brier"] / ref["brier"],
        "info_gain_per_row": ref["log_loss"] - m["log_loss"],
        "info_gain_per_event": gain_total / max(m["n_positive"], 1),
        "pr_auc_lift": (m["pr_auc"] / ref["pr_auc"]) if (m["pr_auc"] and ref["pr_auc"]) else None,
        "roc_auc_delta": (m["roc_auc"] - ref["roc_auc"]) if (m["roc_auc"] and ref["roc_auc"]) else None,
    }



def week_blocks(days):
    """Block id per row = ISO week of its origin day. Rows in the same week
    share the same earthquake sequences, so they are resampled together."""
    d = pd.to_datetime(pd.Series(days), utc=True)
    return (d.dt.isocalendar().year.astype(int) * 100 + d.dt.isocalendar().week.astype(int)).to_numpy()


def block_bootstrap(y, preds, blocks, reference=None, n_boot=1000, seed=42, alpha=0.05):
    """Percentile confidence intervals by resampling whole blocks (weeks)
    with replacement. preds: {name: probability array}. For every forecast:
    ROC-AUC, PR-AUC, Brier, log-loss; with `reference` (a key of preds) also
    the per-resample DIFFERENCE to the reference (log-loss and Brier: model
    minus reference, so < 0 = better; PR/ROC-AUC: model minus reference,
    > 0 = better) - a difference whose interval excludes 0 is a skill
    difference the test period supports, not noise.
    Returns a long DataFrame: forecast, metric, estimate, ci_low, ci_high."""
    y = np.asarray(y)
    uniq, inv = np.unique(blocks, return_inverse=True)
    members = [np.where(inv == b)[0] for b in range(len(uniq))]
    rng = np.random.default_rng(seed)
    point = {n: probabilistic_metrics(y, p) for n, p in preds.items()}
    keys = ["roc_auc", "pr_auc", "brier", "log_loss"]
    samples = {(n, k): [] for n in preds for k in keys}
    if reference is not None:
        samples.update({(n, f"{k}_minus_ref"): [] for n in preds if n != reference for k in keys})
    for _ in range(n_boot):
        idx = np.concatenate([members[b] for b in rng.integers(0, len(members), len(members))])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        mb = {n: probabilistic_metrics(yb, np.asarray(p)[idx]) for n, p in preds.items()}
        for n in preds:
            for k in keys:
                samples[(n, k)].append(mb[n][k])
                if reference is not None and n != reference:
                    samples[(n, f"{k}_minus_ref")].append(mb[n][k] - mb[reference][k])
    rows = []
    for (n, k), vals in samples.items():
        base_k = k.replace("_minus_ref", "")
        est = point[n][base_k] - (point[reference][base_k] if k.endswith("_minus_ref") else 0.0)
        lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2]) if vals else (np.nan, np.nan)
        rows.append({"forecast": n, "metric": k, "estimate": est, "ci_low": float(lo), "ci_high": float(hi),
                     "n_boot": len(vals), "n_blocks": len(uniq)})
    return pd.DataFrame(rows)
