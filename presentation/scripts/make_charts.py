"""Generate every data chart for the review presentation from the project's
real outputs. Run from anywhere:  py -3.14 presentation/scripts/make_charts.py
Each figure's source files are listed in its docstring and in slides.md."""
import json
import subprocess

import joblib
import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from style import AQUA, BLUE, FAMILY_COLOR, FAMILY_LABEL, GREY, INK, INK_2, LIGHT_BLUE, ORANGE, OUT as OUT_DIR, ROOT, save

O = ROOT / "outputs"
ETAS = "Baseline: ETAS (Omori-Utsu)"
SHORT = {"Baseline: cell base rate": "Cell base rate", "Baseline: recent-activity persistence": "Persistence",
         ETAS: "ETAS (Omori-Utsu)"}


def load_json(p):
    return json.loads((O / p).read_text(encoding="utf-8"))


def catalog():
    df = pd.read_csv(O / "02_processed/02_cleaned_catalog.csv", usecols=["time", "latitude", "longitude", "mag"])
    df["time"] = pd.to_datetime(df["time"], format="mixed", utc=True)
    return df


def fig_events_per_month(df):
    """Source: outputs/02_processed/02_cleaned_catalog.csv"""
    m = df.set_index("time").resample("MS")
    allc, sig = m.size(), m["mag"].apply(lambda s: (s >= 4.5).sum())
    last_full = allc.index[-1] if df["time"].max().day > 25 else allc.index[-2]
    allc, sig = allc[allc.index <= last_full], sig[sig.index <= last_full]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for ax, s, title, color in ((axes[0], allc, "All catalog events per month (all magnitudes)", BLUE),
                                (axes[1], sig, "Target events per month (M ≥ 4.5)", ORANGE)):
        ax.bar(s.index.tz_localize(None), s.values, width=22, color=color)
        ax.set_title(title, loc="left", fontsize=14)
        ax.set_ylabel("events")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    return save(fig, "fig_events_per_month.png")


def fig_magnitude_distribution(df):
    """Source: outputs/02_processed/02_cleaned_catalog.csv (Gutenberg-Richter view)"""
    bins = np.round(np.arange(np.floor(df["mag"].min()), df["mag"].max() + 0.2, 0.1), 1)
    counts, edges = np.histogram(df["mag"], bins=bins)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.bar(edges[:-1], counts, width=0.09, align="edge", color=[ORANGE if e >= 4.45 else BLUE for e in edges[:-1]])
    ax.set_yscale("log")
    ax.axvline(4.5, color=INK, lw=1.5, ls="--")
    ax.text(4.6, 1.5, "target\nthreshold M 4.5", fontsize=12, color=INK)
    ax.set_xlabel("magnitude (0.1 bins)")
    ax.set_ylabel("number of events (log scale)")
    ax.set_title("Magnitude distribution of the catalog", loc="left")
    n_sig = int((df["mag"] >= 4.5).sum())
    ax.text(0.01, 0.97, f"{len(df):,} events · {n_sig:,} with M ≥ 4.5", transform=ax.transAxes,
            ha="left", va="top", fontsize=12, color=INK_2)
    return save(fig, "fig_magnitude_distribution.png")


def fig_active_cells_map(df):
    """Sources: outputs/03_features/03_active_cells.csv, outputs/02_processed/02_cleaned_catalog.csv"""
    cells = pd.read_csv(O / "03_features/03_active_cells.csv")
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.scatter(df["longitude"], df["latitude"], s=0.15, color="#cfcdc7", rasterized=True, label="_all events")
    for kind, color, label in (("static", BLUE, "active by end of training"), ("joined", ORANGE, "joined later (causal entry)")):
        c = cells[cells["kind"] == kind]
        ax.scatter(c["cell_lon"], c["cell_lat"], s=26, color=color, edgecolor="white", linewidth=0.6,
                   label=f"{label} ({len(c)})")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-70, 80)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(f"{len(cells)} modelled 1° × 1° cells (grey = every catalog event)", loc="left")
    ax.legend(loc="lower left", markerscale=1.4)
    return save(fig, "fig_active_cells_map.png")


def fig_positive_rate_by_horizon():
    """Source: outputs/03_features/03_feature_engineering_report.json"""
    r = load_json("03_features/03_feature_engineering_report.json")["target_positive_rate_by_horizon_day"]
    h = sorted(int(k) for k in r)
    v = [100 * r[str(k)] for k in h]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(h, v, color=BLUE, width=0.6)
    for x, y in zip(h, v):
        ax.text(x, y + 0.1, f"{y:.1f}%", ha="center", fontsize=12, color=INK)
    ax.set_xticks(h)
    ax.set_ylim(0, max(v) * 1.15)
    ax.set_xlabel("forecast horizon (days ahead)")
    ax.set_ylabel("share of positive examples (%)")
    ax.set_title("Rare-event target: P(M ≥ 4.5 within h days) in the data", loc="left")
    return save(fig, "fig_positive_rate_by_horizon.png")


def fig_split_timeline():
    """Source: outputs/04_models/04_split_summary.json"""
    s = load_json("04_models/04_split_summary.json")
    parts = [("Train", s["train_date_range"], s["train_rows"], s["train_positive_rate"], BLUE),
             ("Validation", s["val_date_range"], s["val_rows"], s["val_positive_rate"], ORANGE),
             ("Test", s["test_date_range"], s["test_rows"], s["test_positive_rate"], AQUA)]
    fig, ax = plt.subplots(figsize=(13, 3.8))
    for i, (name, (a, b), rows, rate, color) in enumerate(parts):
        a, b = pd.Timestamp(a).tz_localize(None), pd.Timestamp(b).tz_localize(None)
        ax.barh(0, (b - a).days, left=a, height=0.5, color=color)
        ax.text(a + (b - a) / 2, 0.02, f"{name}\n{rows:,} cell-days\n{100 * rate:.1f}% positive",
                ha="center", va="center", fontsize=11, color="white" if name != "Test" else INK, fontweight="bold")
        ax.text(a + (b - a) / 2, -0.38, f"{a:%d %b %y} - {b:%d %b %y}", ha="center", fontsize=10, color=INK_2)
    ax.set_yticks([])
    ax.set_ylim(-0.6, 0.5)
    ax.grid(False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_title("Chronological split with 7-day purge gaps (no label crosses a boundary)", loc="left")
    return save(fig, "fig_split_timeline.png")


def model_table():
    ev, bl = load_json("05_metrics/05_evaluation_metrics.json"), load_json("05_metrics/05_baseline_metrics.json")["metrics"]
    rows = [{"name": n, "family": m["family"], "pr_auc": m["pr_auc"], "log_loss": m["log_loss"], "roc_auc": m["roc_auc"],
             "brier": m["brier_score"]} for n, m in ev.items()]
    rows += [{"name": SHORT[n], "family": "baseline", "pr_auc": m["pr_auc"], "log_loss": m["log_loss"],
              "roc_auc": m["roc_auc"], "brier": m["brier"]} for n, m in bl.items()]
    return pd.DataFrame(rows)


def fig_model_comparison():
    """Sources: outputs/05_metrics/05_evaluation_metrics.json, 05_baseline_metrics.json"""
    t = model_table()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
    for ax, col, title, better in ((axes[0], "pr_auc", "PR-AUC (higher is better)", "high"),
                                   (axes[1], "log_loss", "Log-loss (lower is better)", "low")):
        d = t.sort_values(col, ascending=(better == "high"))
        if col == "pr_auc":      # bars only where the axis starts at zero
            ax.barh(d["name"], d[col], color=[FAMILY_COLOR[f] for f in d["family"]], height=0.65)
        else:                    # log-loss axis does not start at zero -> dots, not bars
            ax.scatter(d[col], d["name"], s=110, color=[FAMILY_COLOR[f] for f in d["family"]], zorder=3)
        for y, v in enumerate(d[col]):
            ax.text(v, y, f" {v:.3f}" if col == "pr_auc" else f" {v:.4f}", va="center", fontsize=10, color=INK)
        lo = d[col].min()
        if col == "log_loss":
            ax.set_xlim(lo * 0.95, d[col].max() * 1.04)
        else:
            ax.set_xlim(0, d[col].max() * 1.15)
        ax.set_title(title, loc="left")
        ax.tick_params(axis="y", labelsize=11)
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLOR[f]) for f in FAMILY_LABEL]
    fig.suptitle("Test period 16 Jul - 14 Oct 2026: every model vs the three baselines", x=0.01, ha="left",
                 fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(handles, FAMILY_LABEL.values(), loc="upper left", ncol=4, bbox_to_anchor=(0.01, 0.93))
    path = OUT_DIR / "fig_model_comparison.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("  wrote assets/fig_model_comparison.png")
    return path


def fig_ci_vs_etas():
    """Source: outputs/05_metrics/05_bootstrap_ci.csv (200 week-block bootstrap resamples)"""
    ci = pd.read_csv(O / "05_metrics/05_bootstrap_ci.csv")
    ev = load_json("05_metrics/05_evaluation_metrics.json")
    d = ci[(ci["metric"] == "log_loss_minus_ref") & (ci["forecast"].isin(ev))].copy()
    d["family"] = d["forecast"].map(lambda n: ev[n]["family"])
    d = d.sort_values("estimate", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 5.6))
    for y, r in enumerate(d.itertuples()):
        ax.plot([r.ci_low, r.ci_high], [y, y], color=FAMILY_COLOR[r.family], lw=3, solid_capstyle="round")
        ax.plot(r.estimate, y, "o", color=FAMILY_COLOR[r.family], ms=9, markeredgecolor="white", markeredgewidth=1.5)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d["forecast"])
    ax.axvline(0, color=INK, lw=1.2)
    ax.set_ylim(-1.1, len(d) - 0.5)
    ax.text(0, -0.85, " ETAS level", fontsize=11, color=INK, va="center")
    ax.set_xlabel("log-loss of model minus ETAS  (left of 0 = better than ETAS)")
    ax.set_title("95% confidence intervals from a week-block bootstrap", loc="left")
    return save(fig, "fig_ci_vs_etas.png")


def fig_calibration_effect():
    """Source: outputs/05_metrics/05_calibration_effect.csv"""
    c = pd.read_csv(O / "05_metrics/05_calibration_effect.csv")
    ev = load_json("05_metrics/05_evaluation_metrics.json")
    c = c[c["model"].isin(ev)].copy()
    c["family"] = c["model"].map(lambda n: ev[n]["family"])
    c = c.sort_values("cal_mean_predicted")
    fig, ax = plt.subplots(figsize=(11, 5.6))
    y = np.arange(len(c))
    ax.scatter(c["raw_mean_predicted"], y, s=90, color=LIGHT_BLUE, edgecolor=BLUE, zorder=3, label="raw model output")
    ax.scatter(c["cal_mean_predicted"], y, s=90, color=BLUE, zorder=3, label="after calibration")
    for yi, (a, b) in enumerate(zip(c["raw_mean_predicted"], c["cal_mean_predicted"])):
        ax.annotate("", xy=(b, yi), xytext=(a, yi), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.2))
    rate = c["positive_rate"].iloc[0]
    ax.axvline(rate, color=ORANGE, lw=2, ls="--")
    ax.text(rate, -0.9, f" actual event rate {100 * rate:.1f}%", color=INK, fontsize=11, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(c["model"])
    ax.set_xlabel("mean predicted probability on the test set")
    ax.set_ylim(-1.3, len(c) - 0.5)
    ax.set_title("Calibration brings every model to the real event rate", loc="left")
    ax.legend(loc="upper right")
    return save(fig, "fig_calibration_effect.png")


def fig_horizon_skill():
    """Source: outputs/05_metrics/05_metrics_by_horizon.csv"""
    h = pd.read_csv(O / "05_metrics/05_metrics_by_horizon.csv")
    best = load_json("05_metrics/05_best_model.json")["best_model"]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    for name, color, label in ((best, BLUE, f"{best} (selected)"), (ETAS, GREY, "ETAS baseline")):
        s = h[h["model"] == name].sort_values("horizon_day")
        ax.plot(s["horizon_day"], s["pr_auc"], marker="o", color=color, lw=2.5, ms=8, label=label)
        ax.text(7.1, s["pr_auc"].iloc[-1], f"{s['pr_auc'].iloc[-1]:.3f}", va="center", fontsize=11, color=INK)
    s = h[h["model"] == best].sort_values("horizon_day")
    ax.plot(s["horizon_day"], s["positive_rate"], ls="--", color=INK_2, lw=1.5, label="random guessing (= event rate)")
    ax.set_xlabel("forecast horizon (days ahead)")
    ax.set_ylabel("PR-AUC")
    ax.set_xticks(range(1, 8))
    ax.set_xlim(0.8, 7.6)
    ax.set_title("Skill at every horizon, test period", loc="left")
    ax.legend(loc="upper left")
    return save(fig, "fig_horizon_skill.png")


def fig_backtest():
    """Sources: outputs/06_backtest/06_backtest_per_date.csv, 06_backtest_summary.json"""
    b = pd.read_csv(O / "06_backtest/06_backtest_per_date.csv")
    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(b))
    ax.bar(x - 0.2, b["pr_auc"], width=0.4, color=ORANGE, label="model PR-AUC")
    ax.bar(x + 0.2, b["actual_rate"], width=0.4, color=GREY, label="random guessing (event rate)")
    for xi, v in zip(x, b["pr_auc"]):
        ax.text(xi - 0.2, v + 0.005, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([c[5:] for c in b["cutoff"]], rotation=0, fontsize=10)
    ax.set_xlabel("forecast date (2026, retrained from scratch at each)")
    ax.set_ylabel("PR-AUC")
    s = load_json("06_backtest/06_backtest_summary.json")
    ax.set_title(f"Walk-forward backtest: {s['n_cutoffs']} retrains, mean ROC-AUC {s['mean_roc_auc']:.3f}", loc="left")
    ax.legend(loc="upper right")
    return save(fig, "fig_backtest.png")


def fig_feature_importance():
    """Sources: outputs/04_models/04_model_lightgbm.pkl, 04_feature_columns.json (gain importance)"""
    model = joblib.load(O / "04_models/04_model_lightgbm.pkl")
    cols = load_json("04_models/04_feature_columns.json")["feature_columns"]
    gain = pd.Series(model.booster_.feature_importance(importance_type="gain"), index=cols)
    top = (gain / gain.sum()).sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.barh(top.index, 100 * top.values, color=ORANGE, height=0.65)
    for y, v in enumerate(100 * top.values):
        ax.text(v, y, f" {v:.1f}%", va="center", fontsize=10, color=INK)
    ax.set_xlabel("share of total split gain (%)")
    ax.set_title("What the LightGBM model relies on (top 12 features)", loc="left")
    ax.tick_params(axis="y", labelsize=11)
    return save(fig, "fig_feature_importance.png")


def fig_gantt():
    """Sources: docs/project_proposal.pptx (file date), git log; pending items from PROJECT_HANDOFF.md"""
    log = subprocess.run(["git", "-C", str(ROOT), "log", "--format=%ad|%s", "--date=short"],
                         capture_output=True, text=True).stdout
    commits = [(pd.Timestamp(l.split("|")[0]), l.split("|", 1)[1]) for l in log.strip().split("\n")]

    def first(word):
        return min(d for d, s in commits if word.lower() in s.lower())

    def last(word):
        return max(d for d, s in commits if word.lower() in s.lower())
    today = pd.Timestamp("2026-10-22")
    proposal = pd.Timestamp("2026-08-29")   # file date of docs/project_proposal.pptx
    done = [  # (task, start = first matching commit, end = last matching commit)
        ("Pipeline: data, cleaning, features, 3 models", first("Initial commit"), first("Initial commit")),
        ("Dashboard (first version) + tests", first("stage 08"), last("webapp")),
        ("Multi-horizon target + retrain", first("multi-horizon"), first("Retrain on multi-horizon")),
        ("Baselines + calibration", first("baselines"), first("Calibrate")),
        ("Leak-free refresh, new features, deep learning", first("Refresh catalog"), first("Step 4")),
        ("Clean-up, renaming, confidence intervals", first("minimal"), today),
    ]
    planned = ["Rolling evaluation (weekly cutoffs)", "Dashboard: alerts, top-risk table, comparison",
               "Final report + review"]
    fig, ax = plt.subplots(figsize=(12, 5.8))
    rows = [(n, a, b, True) for n, a, b in done] + [(n, None, None, False) for n in planned]
    for i, (name, a, b, is_done) in enumerate(reversed(rows)):
        if is_done:
            b = max(b, a + pd.Timedelta(days=2))
            ax.barh(i, (b - a).days, left=a, height=0.55, color=BLUE)
        else:
            a = today + pd.Timedelta(days=1)
            ax.barh(i, 20, left=a, height=0.55, color=LIGHT_BLUE, edgecolor=BLUE, hatch="//", linewidth=1.2)
            ax.text(a + pd.Timedelta(days=10), i, "planned - set dates", ha="center", va="center", fontsize=9,
                    color=INK, bbox=dict(facecolor="#fcfcfb", edgecolor="none", pad=1))
        ax.text(a - pd.Timedelta(days=1), i, name, ha="right", va="center", fontsize=11, color=INK)
    ax.plot(proposal, len(rows) - 0.4, marker="D", color=ORANGE, ms=11, clip_on=False)
    ax.text(proposal, len(rows) - 0.4, "  proposal (29 Aug)", va="center", fontsize=11, color=INK)
    ax.axvline(today, color=ORANGE, lw=2)
    ax.text(today, -0.9, " today", color=INK, fontsize=11)
    ax.set_yticks([])
    ax.set_ylim(-1.2, len(rows))
    ax.set_xlim(pd.Timestamp("2026-07-20"), today + pd.Timedelta(days=24))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_title("Project timeline from git history: done (solid) vs pending (hatched)", loc="left")
    return save(fig, "fig_gantt.png")


if __name__ == "__main__":
    df = catalog()
    fig_events_per_month(df)
    fig_magnitude_distribution(df)
    fig_active_cells_map(df)
    fig_positive_rate_by_horizon()
    fig_split_timeline()
    fig_model_comparison()
    fig_calibration_effect()
    fig_horizon_skill()
    fig_backtest()
    fig_feature_importance()
    fig_gantt()
    if (O / "05_metrics/05_bootstrap_ci.csv").exists():
        fig_ci_vs_etas()
