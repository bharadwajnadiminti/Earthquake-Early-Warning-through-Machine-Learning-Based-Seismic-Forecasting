"""Draw the presentation diagrams as 300-dpi PNGs (matplotlib, so no browser
or online renderer is needed) and write each one's Mermaid source next to it
(assets/diagrams/*.mmd) for tools that render Mermaid themselves.
Run: py -3.14 presentation/scripts/make_diagrams.py"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from style import AQUA, BLUE, GREY, INK, INK_2, LIGHT_BLUE, ORANGE, OUT, SURFACE, save

MMD = OUT / "diagrams"
MMD.mkdir(exist_ok=True)
FILL = {"data": "#cde2fb", "proc": "#fde3d6", "model": "#d4f2e6", "out": "#ecebe7", "theory": "#fff1cc"}
EDGE = {"data": BLUE, "proc": ORANGE, "model": AQUA, "out": GREY, "theory": "#c98500"}


def box(ax, x, y, w, h, text, kind, size=11, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=FILL[kind], edgecolor=EDGE[kind], linewidth=1.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, fontweight="bold" if bold else "normal",
            linespacing=1.3)


def arrow(ax, a, b, text=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=INK_2, lw=1.4,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.18, text, ha="center", fontsize=9, color=INK_2)


def canvas(w=16, h=8.5):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    fig.patch.set_facecolor(SURFACE)
    return fig, ax


def pipeline():
    fig, ax = canvas(16, 7.6)
    ax.text(0.3, 7.15, "Methodology: one reproducible pipeline, seven numbered stages", fontsize=17,
            fontweight="bold", color=INK)
    top = [(1.5, "USGS FDSN\nevent API", "data"), (4.0, "01 Fetch\nincremental,\ndedupe by ID", "proc"),
           (6.5, "02 Preprocess\nclean, UTC,\nsort", "proc"), (9.0, "03 Build features\n1° grid, causal\nfeatures + 7 labels", "proc"),
           (11.5, "04 Train\n9 models, search,\ncalibration", "model"), (14.2, "05 Evaluate\ntest split vs\n3 baselines + CIs", "model")]
    for x, t, k in top:
        box(ax, x, 5.3, 2.1, 1.6, t, k)
    for (x1, _, _), (x2, _, _) in zip(top, top[1:]):
        arrow(ax, (x1 + 1.08, 5.3), (x2 - 1.08, 5.3))
    bottom = [(14.2, "06 Backtest\nretrain at 10\nforecast dates", "model"), (11.5, "07 Report\nmetrics, plots,\nfinal_report.md", "out"),
              (6.5, "Web dashboard\nFlask + Google Maps\nP(M≥4.5 by day 1-7)", "out")]
    for x, t, k in bottom:
        box(ax, x, 2.4, 2.4 if x == 6.5 else 2.1, 1.6, t, k)
    arrow(ax, (14.2, 4.48), (14.2, 3.22))
    arrow(ax, (13.13, 2.4), (12.57, 2.4))
    arrow(ax, (11.5, 4.48), (7.2, 3.22), "trained models + calibrators", rad=-0.1)
    ax.text(0.4, 0.55, "Data: 2025-01-01 to 2026-10-21 · split by fixed dates with 7-day purge gaps · "
            "best model chosen on validation log-loss, never on test", fontsize=11, color=INK_2)
    for i, (k, lab) in enumerate((("data", "data source"), ("proc", "data processing"), ("model", "modelling"),
                                  ("out", "outputs"))):
        ax.add_patch(FancyBboxPatch((0.4 + i * 2.6, 1.0), 0.35, 0.3, boxstyle="round,pad=0.01", facecolor=FILL[k],
                                    edgecolor=EDGE[k]))
        ax.text(0.85 + i * 2.6, 1.15, lab, va="center", fontsize=10, color=INK_2)
    (MMD / "pipeline.mmd").write_text("""flowchart LR
  A[USGS FDSN event API] --> B[01 Fetch: incremental, dedupe by ID]
  B --> C[02 Preprocess: clean, UTC, sort]
  C --> D[03 Build features: 1 deg grid, causal features + 7 labels]
  D --> E[04 Train: 9 models, search, calibration]
  E --> F[05 Evaluate: test split vs 3 baselines + CIs]
  F --> G[06 Backtest: retrain at 10 forecast dates]
  G --> H[07 Report]
  E --> I[Web dashboard: Flask + Google Maps, P(M>=4.5 by day 1-7)]
""", encoding="utf-8")
    return save(fig, "fig_pipeline.png")


def framework():
    fig, ax = canvas(16, 8.2)
    ax.text(0.3, 7.75, "Conceptual framework: seismology laws -> features -> models -> calibrated early warning",
            fontsize=16, fontweight="bold", color=INK)
    theory = [("Gutenberg-Richter law\nfrequency vs magnitude\n(b-value)", 6.4), ("Omori-Utsu law\naftershock rate decays\nwith time", 4.9),
              ("ETAS clustering\nquakes trigger quakes,\nnearby cells interact", 3.4), ("Catalog completeness\nMc differs by network\nand region", 1.9)]
    feats = [("magnitude stats, b-values,\nM≥4.5 counts", 6.4), ("Omori intensity,\ndecayed counts, recency", 4.9),
             ("neighbour-cell activity,\ncell prior hit rates", 3.4), ("per-cell Mc,\nevent counts, depth", 1.9)]
    ax.text(2.2, 7.15, "THEORY", ha="center", fontsize=12, fontweight="bold", color=INK_2)
    ax.text(6.3, 7.15, "FEATURES (causal: past only)", ha="center", fontsize=12, fontweight="bold", color=INK_2)
    ax.text(10.4, 7.15, "MODELS", ha="center", fontsize=12, fontweight="bold", color=INK_2)
    ax.text(14.1, 7.15, "OUTPUT", ha="center", fontsize=12, fontweight="bold", color=INK_2)
    for (t, y), (f, _) in zip(theory, feats):
        box(ax, 2.2, y, 3.4, 1.2, t, "theory", size=10.5)
        box(ax, 6.3, y, 3.4, 1.2, f, "data", size=10.5)
        arrow(ax, (3.92, y), (4.58, y))
        arrow(ax, (8.02, y), (8.75, 4.15), rad=0.0)
    box(ax, 10.4, 4.15, 3.2, 4.4, "Boosted trees\n(XGBoost, LightGBM)\n\nAdaBoost\n(DT, RF)\n\nNeural nets\n(MLP, CNN, GRU,\nLSTM, Bi-LSTM)\n\n+ horizon handling:\ncumulative / monotone /\nhazard", "model", size=10.5)
    box(ax, 14.1, 5.2, 3.0, 1.5, "Calibrated probability\nP(M≥4.5 in cell\nwithin h days), h=1..7", "out", size=10.5, bold=True)
    box(ax, 14.1, 2.9, 3.0, 1.5, "Early-warning map\n+ Gutenberg-Richter\nmagnitude readout", "out", size=10.5)
    arrow(ax, (12.02, 5.0), (12.58, 5.2))
    arrow(ax, (14.1, 4.43), (14.1, 3.67))
    ax.text(10.4, 1.25, "Judged against the same laws as baselines:\ncell base rate · persistence · ETAS (Ogata 1988)",
            ha="center", fontsize=10.5, color=INK_2)
    (MMD / "conceptual_framework.mmd").write_text("""flowchart LR
  subgraph Theory
    GR[Gutenberg-Richter law: b-value]
    OU[Omori-Utsu law: aftershock decay]
    ET[ETAS: triggering, spatial clustering]
    MC[Catalog completeness Mc]
  end
  subgraph Features[Causal features]
    F1[magnitude stats, b-values, M>=4.5 counts]
    F2[Omori intensity, decayed counts, recency]
    F3[neighbour activity, cell prior hit rates]
    F4[per-cell Mc, event counts, depth]
  end
  GR --> F1
  OU --> F2
  ET --> F3
  MC --> F4
  F1 & F2 & F3 & F4 --> M[Models: boosted trees, AdaBoost, neural nets + horizon handling]
  M --> P[Calibrated P(M>=4.5 within h days)]
  P --> W[Early-warning map + G-R magnitude readout]
  B[Baselines: cell rate, persistence, ETAS] -.compare.-> P
""", encoding="utf-8")
    return save(fig, "fig_conceptual_framework.png")


def architecture():
    fig, ax = canvas(16, 7.6)
    ax.text(0.3, 7.15, "Neural forecaster: one network, all seven horizons, monotone by construction",
            fontsize=16, fontweight="bold", color=INK)
    box(ax, 2.0, 5.2, 3.1, 1.4, "Tabular features\n(42 causal features +\n14 missing-value flags)", "data", size=10.5)
    box(ax, 2.0, 2.4, 3.1, 1.4, "Last 30 days of activity\n(5 channels per day)", "data", size=10.5)
    box(ax, 5.8, 5.2, 2.6, 1.4, "Dense 128\nDense 128\n(dropout 0.2)", "model", size=10.5)
    box(ax, 5.8, 2.4, 2.6, 1.4, "GRU / LSTM / Bi-LSTM\nor 1D-CNN\n(none for MLP)", "model", size=10.5)
    box(ax, 9.2, 3.8, 2.2, 1.4, "Concatenate\nDense 64", "model", size=10.5)
    box(ax, 12.0, 3.8, 2.3, 1.4, "7 daily hazards\nq1 ... q7\n(sigmoid)", "proc", size=10.5)
    box(ax, 14.7, 3.8, 2.3, 1.8, "P(by day h) =\n1 - Π (1 - q_d)\nd ≤ h", "out", size=11, bold=True)
    arrow(ax, (3.57, 5.2), (4.48, 5.2))
    arrow(ax, (3.57, 2.4), (4.48, 2.4))
    arrow(ax, (7.12, 5.0), (8.08, 4.1))
    arrow(ax, (7.12, 2.6), (8.08, 3.5))
    arrow(ax, (10.32, 3.8), (10.83, 3.8))
    arrow(ax, (13.17, 3.8), (13.53, 3.8))
    ax.text(0.4, 0.75, "Trained with binary cross-entropy on all 7 cumulative labels · early stopping on validation · "
            "then Platt calibration on validation", fontsize=11, color=INK_2)
    ax.text(0.4, 0.3, "Same hazard idea is available to the tree models (discrete-time survival: Singer & Willett 1993)",
            fontsize=11, color=INK_2)
    (MMD / "model_architecture.mmd").write_text("""flowchart LR
  T[Tabular features: 42 causal features + 14 missing-value flags] --> D1[Dense 128 -> Dense 128]
  S[Last 30 days of activity: 5 channels] --> R[GRU / LSTM / Bi-LSTM or 1D-CNN]
  D1 --> C[Concatenate -> Dense 64]
  R --> C
  C --> Q[7 daily hazards q1..q7]
  Q --> P["P(by day h) = 1 - prod(1 - q_d), d <= h"]
""", encoding="utf-8")
    return save(fig, "fig_model_architecture.png")


if __name__ == "__main__":
    pipeline()
    framework()
    architecture()
