#!/usr/bin/env python3
"""
deep_models.py

Deep-learning forecasters (Keras 3 on TensorFlow), trained by stage 04
alongside the boosted trees and scored by stage 05 on the same test rows
(imported; not a pipeline stage).

Every network predicts all seven horizons at once from one (cell, origin
day) row and shares two parts:

  tabular branch   the same stage-03 features the tree models use
                   (signed-log1p, standardised with TRAIN-split statistics,
                   missing values -> train median + the same missing-
                   indicator columns) -> Dense(128) -> Dense(128)
  hazard head      Dense(7, sigmoid) = daily hazards q_1..q_7, composed into
                   P(event by day h) = 1 - prod_{d<=h} (1 - q_d)
                   (the discrete-time hazard identity, scripts/common.py), so
                   the forecast can never fall as h grows; trained with
                   binary cross-entropy on all seven cumulative labels jointly

and differ only in what reads the cell's last SEQ_DAYS days of raw daily
activity (stage 03's 03_daily_sequences.npz: log event count, max
magnitude, target-magnitude count, log energy, neighbour-cell log count):

  "mlp"     no sequence branch (tabular features only - the control)
  "cnn"     1D convolutions + global max pooling (local burst patterns)
  "gru"     GRU(32)
  "lstm"    LSTM(32)
  "bilstm"  Bidirectional LSTM(32). The whole input window lies in the
            past, so reading it backwards leaks nothing; it only doubles
            the parameters.

Why a sequence branch at all: the tabular features summarise history in
fixed windows (7/30/90/365 d) and exponential decays; a sequence layer
reads the recent days one by one and can learn shapes those summaries
flatten (an accelerating swarm, a burst followed by Omori-type decay).

Training: Adam, early stopping on validation loss (best weights restored),
fixed seeds. Saved as <name>.keras plus <name>_prep.json (preprocessing
statistics), not pickled, so loading needs only Keras.
"""

import json
import logging
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from keras import layers, ops  # noqa: E402

logging.getLogger("tensorflow").setLevel(logging.ERROR)   # harmless tf.function retracing notices

import common  # noqa: E402

SEQ_DAYS = 30
SEQ_CHANNELS = ["log_count", "max_mag", "sig_count", "log_energy", "nb_log_count"]
ARCHITECTURES = ["mlp", "cnn", "gru", "lstm", "bilstm"]
INITIAL_HAZARD_LOGIT = float(np.log(0.01 / 0.99))


@keras.saving.register_keras_serializable(package="eq")
class CumulativeFromHazard(layers.Layer):
    """(batch, 7) daily hazards -> (batch, 7) P(event by day h)."""

    def call(self, q):
        q = ops.clip(q, 1e-6, 1 - 1e-6)
        return 1.0 - ops.cumprod(1.0 - q, axis=1)


def build_network(arch, n_tab, n_seq_channels=len(SEQ_CHANNELS), hidden=128, rnn_units=32, dropout=0.2):
    tab_in = keras.Input((n_tab,), name="tabular")
    z = layers.Dense(hidden, activation="relu")(tab_in)
    z = layers.Dropout(dropout)(z)
    z = layers.Dense(hidden, activation="relu")(z)
    z = layers.Dropout(dropout)(z)
    inputs = [tab_in]
    if arch != "mlp":
        seq_in = keras.Input((SEQ_DAYS, n_seq_channels), name="sequence")
        inputs.append(seq_in)
        if arch == "cnn":
            s = layers.Conv1D(32, 5, padding="causal", activation="relu")(seq_in)
            s = layers.Conv1D(32, 5, padding="causal", activation="relu", dilation_rate=2)(s)
            s = layers.GlobalMaxPooling1D()(s)
        elif arch == "gru":
            s = layers.GRU(rnn_units)(seq_in)
        elif arch == "lstm":
            s = layers.LSTM(rnn_units)(seq_in)
        elif arch == "bilstm":
            s = layers.Bidirectional(layers.LSTM(rnn_units))(seq_in)
        else:
            raise ValueError(arch)
        z = layers.Concatenate()([z, s])
    z = layers.Dense(64, activation="relu")(z)
    # bias starts at the logit of a ~1% daily hazard (roughly the observed
    # rate) instead of sigmoid(0) = 50%: standard initialisation for a
    # rare-event output, so training starts near the right scale
    q = layers.Dense(len(common.HORIZONS), activation="sigmoid", name="daily_hazard",
                     bias_initializer=keras.initializers.Constant(INITIAL_HAZARD_LOGIT))(z)
    out = CumulativeFromHazard(name="p_by_day")(q)
    return keras.Model(inputs, out, name=f"eq_{arch}")


class SequenceStore:
    """Stage 03's daily per-cell activity array (cells x days x channels) and
    the lookup from (cell, origin day) -> its last SEQ_DAYS days (days before
    the catalog start are zero)."""

    def __init__(self, path=None, arr=None, day0=None, cell_lat=None, cell_lon=None):
        if path is not None:
            z = np.load(path, allow_pickle=False)
            arr, day0, cell_lat, cell_lon = z["arr"], str(z["day0"]), z["cell_lat"], z["cell_lon"]
        self.arr = np.asarray(arr, dtype=np.float32)
        self.day0 = pd.Timestamp(day0).tz_localize("UTC") if pd.Timestamp(day0).tzinfo is None else pd.Timestamp(day0)
        self.cell_index = {(float(a), float(b)): i for i, (a, b) in enumerate(zip(cell_lat, cell_lon))}

    def windows(self, wide):
        """(n_rows, SEQ_DAYS, channels). Rows whose cell is not in the store,
        or with no cell/day columns, get an all-quiet (zero) window."""
        n = len(wide)
        if n == 0 or not {"cell_lat", "cell_lon", "day"} <= set(wide.columns):
            return np.zeros((n, SEQ_DAYS, self.arr.shape[2]), dtype=np.float32)
        ci = np.array([self.cell_index.get((float(a), float(b)), -1) for a, b in zip(wide["cell_lat"], wide["cell_lon"])])
        di = (pd.to_datetime(wide["day"], utc=True) - self.day0).dt.days.to_numpy()
        offs = np.arange(-SEQ_DAYS + 1, 1)
        idx = di[:, None] + offs[None, :]
        out = self.arr[np.maximum(ci, 0)[:, None], np.clip(idx, 0, self.arr.shape[1] - 1)]
        out[(idx < 0) | (idx >= self.arr.shape[1])] = 0.0
        out[ci < 0] = 0.0
        return out


class NeuralForecaster:
    """Fit / predict / save / load wrapper around build_network."""

    def __init__(self, arch="mlp", epochs=40, batch_size=1024, lr=1e-3, patience=5, seed=42):
        self.arch, self.epochs, self.batch_size, self.lr, self.patience, self.seed = \
            arch, epochs, batch_size, lr, patience, seed

    @staticmethod
    def _slog(X):
        return np.sign(X) * np.log1p(np.abs(X))   # counts/energies are heavy-tailed

    def _tab(self, wide):
        X = self._slog(wide[self.prep["base_cols"]].to_numpy(dtype=np.float64))
        miss = np.isnan(X[:, self.prep["nan_idx"]]).astype(np.float32)
        X = np.where(np.isnan(X), self.prep["median"], X)
        X = (X - self.prep["mean"]) / self.prep["std"]
        return np.concatenate([X, miss], axis=1).astype(np.float32)

    def _seq(self, wide, store):
        return store.windows(wide) / np.asarray(self.prep["seq_scale"], dtype=np.float32)

    def _inputs(self, wide, store):
        if self.arch == "mlp":
            return [self._tab(wide)]
        return [self._tab(wide), self._seq(wide, store)]

    def fit(self, train_wide, val_wide, base_cols, nan_cols, store=None, verbose=2):
        keras.utils.set_random_seed(self.seed)
        X = self._slog(train_wide[list(base_cols)].to_numpy(dtype=np.float64))
        median = np.nanmedian(X, axis=0)
        Xf = np.where(np.isnan(X), median, X)
        seq_scale = np.ones(len(SEQ_CHANNELS))
        if store is not None:
            tr_seq = store.windows(train_wide)
            seq_scale = np.maximum(tr_seq.reshape(-1, tr_seq.shape[2]).std(axis=0), 1e-6)
        self.prep = {"base_cols": list(base_cols), "nan_cols": list(nan_cols),
                     "nan_idx": [list(base_cols).index(c) for c in nan_cols],
                     "median": median, "mean": Xf.mean(axis=0), "std": np.maximum(Xf.std(axis=0), 1e-6),
                     "seq_scale": seq_scale}
        xtr, xva = self._inputs(train_wide, store), self._inputs(val_wide, store)
        ytr = train_wide[common.TARGET_COLS].to_numpy(np.float32)
        yva = val_wide[common.TARGET_COLS].to_numpy(np.float32)
        self.model = build_network(self.arch, xtr[0].shape[1])
        self.model.compile(optimizer=keras.optimizers.Adam(self.lr), loss="binary_crossentropy")
        stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.patience, restore_best_weights=True)
        h = self.model.fit(xtr, ytr, validation_data=(xva, yva), epochs=self.epochs,
                           batch_size=self.batch_size, callbacks=[stop], verbose=verbose)
        self.history = {k: [float(v) for v in vals] for k, vals in h.history.items()}
        self.best_val_loss = float(min(self.history["val_loss"]))
        self.epochs_trained = len(self.history["val_loss"])
        return self

    def predict_cumulative(self, wide, store=None):
        """(n_rows, 7) uncalibrated P(event by day h)."""
        return np.asarray(self.model.predict(self._inputs(wide, store), batch_size=8192, verbose=0), dtype=np.float64)

    def save(self, model_path, prep_path):
        self.model.save(model_path)
        meta = {"arch": self.arch, **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.prep.items()},
                "best_val_loss": self.best_val_loss, "epochs_trained": self.epochs_trained, "history": self.history}
        with open(prep_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)

    @classmethod
    def load(cls, model_path, prep_path):
        with open(prep_path, encoding="utf-8") as f:
            meta = json.load(f)
        obj = cls(arch=meta["arch"])
        obj.prep = {k: (np.asarray(meta[k]) if k in ("median", "mean", "std", "seq_scale") else meta[k])
                    for k in ("base_cols", "nan_cols", "nan_idx", "median", "mean", "std", "seq_scale")}
        obj.model = keras.models.load_model(model_path)
        return obj
