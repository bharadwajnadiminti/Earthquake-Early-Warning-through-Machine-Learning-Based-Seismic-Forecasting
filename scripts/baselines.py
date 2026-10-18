#!/usr/bin/env python3
"""
baselines.py

Reference forecasts the ML models are scored AGAINST (imported by stages 06
and 09; not a pipeline stage on its own). A ROC-AUC of 0.92 means little on
its own for this problem: most of it can come from simply knowing which
cells are seismically active. These baselines make that explicit, so model
skill can be quoted as improvement over a reference rather than over chance.

All three are fit on the TRAINING rows only and output a probability for
every (cell, day, horizon_day) row of the same feature matrix the models use,
so they are scored on exactly the same rows with exactly the same metrics.

  1. CellRateBaseline - "climatology": P(target | cell, horizon_day) = the
     cell's own training-period event frequency at that horizon, shrunk
     towards the global per-horizon rate (Beta prior, PRIOR_ROWS
     pseudo-rows) so a cell with little history does not get a 0 or 1.
     Ignores everything about the current state of the cell.

  2. PersistenceBaseline - "recent activity persists": P(target |
     horizon_day, recency bucket) where the bucket is how recently the cell
     last had a target-magnitude event (within 7 / 30 / 90 / 365 days, or
     not in the last year), read from the rolling_max_mag_{w}d features.
     Ignores which cell it is.

  3. EtasBaseline - simplified ETAS / Omori-Utsu model, the domain-standard
     reference for short-term earthquake forecasting (Ogata 1988). Expected
     number of target events in cell c during (t, t+h]:

        Lambda = beta * mu_c * h
               + K * sum_{past events i, M_i >= M_TRIG} 10^(alpha (M_i - M_TRIG))
                       * integral_{t - t_i}^{t - t_i + h} (tau + c)^(-p) dtau
                       * (1 if i is in cell c, w if i is in one of c's 8 neighbours)

        P(>= 1 target event) = 1 - exp(-Lambda)       (Poisson)

     mu_c is the cell's training-period target-event rate per day; beta, K,
     w are fit by maximum likelihood (Bernoulli likelihood of the training
     labels), alpha and p by a small grid around literature values
     (alpha 0.1-1.0, p 1.0-1.8; literature values are alpha ~ 1, p ~ 1.1), c is fixed at 0.05 day. Events are binned to the
     day and placed at mid-day, so an event on the origin day itself is
     0.5 day old. Only events up to the end of day t enter row (c, t), so
     there is no look-ahead. Simplifications versus a full ETAS fit
     (documented, not hidden): single-generation triggering on the 1-degree
     grid instead of a continuous spatial kernel, parameters fit to the
     binary labels rather than the point-process likelihood, and a fixed
     triggering threshold M_TRIG = 4.0 (roughly the global completeness
     level of the USGS catalog, so the triggering input is comparable
     across cells).

Also here: `probabilistic_metrics` (ROC-AUC, PR-AUC, Brier, log-loss) and
`skill_vs_reference` (Brier skill score, information gain, PR-AUC lift),
used for every model-vs-baseline table.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import fftconvolve
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

PRIOR_ROWS = 20.0
EPS = 1e-6
NEIGHBOR_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# --------------------------------------------------------------------- metrics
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


# ------------------------------------------------------------------- baselines
class CellRateBaseline:
    name = "Baseline: cell base rate"

    def fit(self, train):
        self.global_h = train.groupby("horizon_day")["target"].mean()
        g = train.groupby(["cell_lat", "cell_lon", "horizon_day"])["target"].agg(["sum", "count"]).reset_index()
        prior = g["horizon_day"].map(self.global_h)
        g["rate"] = (g["sum"] + PRIOR_ROWS * prior) / (g["count"] + PRIOR_ROWS)
        self.table = g[["cell_lat", "cell_lon", "horizon_day", "rate"]]
        return self

    def predict(self, df):
        out = df[["cell_lat", "cell_lon", "horizon_day"]].merge(
            self.table, on=["cell_lat", "cell_lon", "horizon_day"], how="left")["rate"].to_numpy()
        fallback = df["horizon_day"].map(self.global_h).to_numpy()
        return np.where(np.isnan(out), fallback, out)


class PersistenceBaseline:
    name = "Baseline: recent-activity persistence"
    WINDOWS = [7, 30, 90, 365]

    def __init__(self, mag_threshold=4.5):
        self.mag_threshold = mag_threshold

    def _bucket(self, df):
        bucket = np.full(len(df), len(self.WINDOWS))
        # widest window first so the narrowest matching window wins
        for i in reversed(range(len(self.WINDOWS))):
            col = f"rolling_max_mag_{self.WINDOWS[i]}d"
            bucket = np.where(df[col].to_numpy() >= self.mag_threshold, i, bucket)
        return bucket

    def fit(self, train):
        t = pd.DataFrame({"h": train["horizon_day"].to_numpy(), "b": self._bucket(train),
                          "y": train["target"].to_numpy()})
        self.global_h = t.groupby("h")["y"].mean()
        g = t.groupby(["h", "b"])["y"].agg(["sum", "count"])
        prior = g.index.get_level_values("h").map(self.global_h)
        self.table = (g["sum"] + PRIOR_ROWS * prior) / (g["count"] + PRIOR_ROWS)
        return self

    def predict(self, df):
        idx = pd.MultiIndex.from_arrays([df["horizon_day"].to_numpy(), self._bucket(df)])
        out = self.table.reindex(idx).to_numpy()
        fallback = df["horizon_day"].map(self.global_h).to_numpy()
        return np.where(np.isnan(out), fallback, out)


class EtasBaseline:
    name = "Baseline: ETAS (Omori-Utsu)"
    M_TRIG = 4.0
    C_DAYS = 0.05
    KERNEL_DAYS = 365
    ALPHA_GRID = [0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0]
    P_GRID = [1.0, 1.15, 1.3, 1.5, 1.8]

    def __init__(self, catalog, mag_threshold=4.5, max_horizon=7, max_fit_rows=2_000_000, seed=42):
        """catalog: cleaned event catalog with time (tz-aware UTC), latitude,
        longitude, mag columns (all of it - only events >= M_TRIG are used)."""
        self.mag_threshold = mag_threshold
        self.max_horizon = max_horizon
        self.max_fit_rows = max_fit_rows
        self.seed = seed
        cat = catalog[catalog["mag"] >= self.M_TRIG][["time", "latitude", "longitude", "mag"]].copy()
        cat["day"] = cat["time"].dt.floor("D")
        cat["clat"] = np.floor(cat["latitude"]).astype(int)
        cat["clon"] = np.floor(cat["longitude"]).astype(int)
        self.cat = cat

    # -- precomputation on a (cells x days) grid
    def _setup_grid(self, df):
        cells = df[["cell_lat", "cell_lon"]].drop_duplicates().reset_index(drop=True)
        self.cell_index = {(float(a), float(b)): i for i, (a, b) in enumerate(zip(cells["cell_lat"], cells["cell_lon"]))}
        floors = [(int(np.floor(a)), int(np.floor(b))) for a, b in zip(cells["cell_lat"], cells["cell_lon"])]
        day_min = min(df["day"].min(), self.cat["day"].min())
        day_max = df["day"].max()
        self.days = pd.date_range(day_min, day_max, freq="D")
        self.day0 = self.days[0]
        n_days = len(self.days)

        cat = self.cat[self.cat["day"] <= day_max]
        d_idx = ((cat["day"] - self.day0).dt.days).to_numpy()
        keys = list(zip(cat["clat"].to_numpy(), cat["clon"].to_numpy()))
        self._ev = pd.DataFrame({"key": keys, "d": d_idx, "mag": cat["mag"].to_numpy()})
        self._floors = floors

        # target-magnitude events per (cell, day) for mu_c
        sig = cat["mag"].to_numpy() >= self.mag_threshold
        self.sig_counts = np.zeros((len(floors), n_days))
        fi = {f: i for i, f in enumerate(floors)}
        for k, d in zip(np.array(keys, dtype=object)[sig], d_idx[sig]):
            i = fi.get(tuple(k))
            if i is not None:
                self.sig_counts[i, d] += 1
        self.n_days = n_days

    def _productivity_grids(self, alpha):
        """(own, neighbour) daily productivity sums sum 10^(alpha (M - M_TRIG)), cells x days."""
        ev = self._ev.copy()
        ev["w"] = 10.0 ** (alpha * (ev["mag"] - self.M_TRIG))
        per_key = ev.groupby(["key", "d"])["w"].sum()
        by_key = {}
        for (k, d), w in per_key.items():
            by_key.setdefault(k, {})[d] = w
        own = np.zeros((len(self._floors), self.n_days))
        nb = np.zeros_like(own)
        for i, (fl, fo) in enumerate(self._floors):
            for d, w in by_key.get((fl, fo), {}).items():
                own[i, d] += w
            for dl, do in NEIGHBOR_OFFSETS:
                for d, w in by_key.get((fl + dl, fo + do), {}).items():
                    nb[i, d] += w
        return own, nb

    def _omori_kernel(self, p, h):
        lag = np.arange(self.KERNEL_DAYS, dtype=float)
        a, b = lag + 0.5 + self.C_DAYS, lag + 0.5 + h + self.C_DAYS
        if abs(p - 1.0) < 1e-9:
            return np.log(b / a)
        return (b ** (1 - p) - a ** (1 - p)) / (1 - p)

    def _triggered(self, grid, p):
        """{h: cells x days array} of sum_past S[s] * F_h(t - s)."""
        out = {}
        for h in range(1, self.max_horizon + 1):
            k = self._omori_kernel(p, h)
            conv = fftconvolve(grid, k[None, :], axes=1)[:, :self.n_days]
            out[h] = np.maximum(conv, 0.0)
        return out

    def _row_index(self, df):
        ci = np.array([self.cell_index.get((float(a), float(b)), -1)
                       for a, b in zip(df["cell_lat"].to_numpy(), df["cell_lon"].to_numpy())])
        di = ((df["day"] - self.day0).dt.days).to_numpy()
        return ci, di, df["horizon_day"].to_numpy().astype(int)

    def _features(self, trig_own, trig_nb, ci, di, h):
        own = np.empty(len(ci))
        nb = np.empty(len(ci))
        for hh in np.unique(h):
            m = h == hh
            own[m] = trig_own[hh][ci[m], di[m]]
            nb[m] = trig_nb[hh][ci[m], di[m]]
        return own, nb

    @staticmethod
    def _lam(theta, base, own, nb):
        beta, K, w = np.exp(theta)
        return beta * base + K * (own + w * nb)

    @classmethod
    def _nll(cls, theta, base, own, nb, y):
        lam = np.maximum(cls._lam(theta, base, own, nb), 1e-12)
        return -(y * np.log(-np.expm1(-lam)) - (1 - y) * lam).mean()

    def fit(self, train, all_rows):
        """train: training rows (day, cell_lat, cell_lon, horizon_day, target).
        all_rows: every row this instance will later predict (used only to
        lay out the cell/day grid - its labels are never read)."""
        self._setup_grid(all_rows)
        train_end = (train["day"].max() - self.day0).days
        n_train_days = max(train_end + 1, 1)
        # background rate per cell: training-period target events per day only
        self.mu = (self.sig_counts[:, :train_end + 1].sum(axis=1) + 0.5) / n_train_days

        if len(train) > self.max_fit_rows:
            train = train.sample(self.max_fit_rows, random_state=self.seed)
        ci, di, h = self._row_index(train)
        y = train["target"].to_numpy().astype(float)
        base = self.mu[ci] * h

        best = None
        for alpha in self.ALPHA_GRID:
            own_g, nb_g = self._productivity_grids(alpha)
            for p in self.P_GRID:
                t_own, t_nb = self._triggered(own_g, p), self._triggered(nb_g, p)
                own, nb = self._features(t_own, t_nb, ci, di, h)
                scale = max(own.mean(), 1e-9)
                theta0 = np.log([0.5, 0.01 / scale, 0.2])
                res = minimize(self._nll, theta0, args=(base, own, nb, y), method="L-BFGS-B",
                               bounds=[(-10, 3), (-25, 10), (-8, 1)])
                if best is None or res.fun < best["nll"]:
                    best = {"nll": float(res.fun), "alpha": alpha, "p": p, "theta": res.x}
        self.alpha, self.p, self.theta = best["alpha"], best["p"], best["theta"]
        own_g, nb_g = self._productivity_grids(self.alpha)
        self._t_own, self._t_nb = self._triggered(own_g, self.p), self._triggered(nb_g, self.p)
        beta, K, w = np.exp(self.theta)
        self.params = {"alpha": self.alpha, "p": self.p, "c_days": self.C_DAYS, "beta": float(beta),
                       "K": float(K), "neighbor_weight": float(w), "m_trig": self.M_TRIG,
                       "train_nll": best["nll"]}
        return self

    def predict(self, df):
        ci, di, h = self._row_index(df)
        if (ci < 0).any():
            raise ValueError("EtasBaseline.predict got a cell that was not in all_rows at fit time")
        own, nb = self._features(self._t_own, self._t_nb, ci, di, h)
        lam = self._lam(self.theta, self.mu[ci] * h, own, nb)
        return -np.expm1(-lam)


def fit_all_baselines(train, all_rows, catalog, mag_threshold=4.5, max_horizon=7):
    """Fit the three baselines on `train`; returns {name: fitted baseline}."""
    out = {}
    for b in (CellRateBaseline().fit(train),
              PersistenceBaseline(mag_threshold).fit(train),
              EtasBaseline(catalog, mag_threshold, max_horizon).fit(train, all_rows)):
        out[b.name] = b
    return out
