"""
Reusable helpers for Transformer RUL experiments on C-MAPSS.

Model-specific only. Shared prep lives elsewhere:
* ``utils.preprocessing`` — RUL / clip / ``get_scaler`` / ``scale_features``
* ``utils.dataset`` — engine-grouped split + ``create_dataloader``
* ``utils.windowing`` — sliding windows (``create_windows`` / ``window_xy``)
* ``utils.evaluation`` — metrics + ``ExperimentTracker`` + shared
  parsimony / scaling helpers
* ``utils.constants`` — EDA column decisions
* ``utils.seed`` — CPU/GPU RNG
"""

from __future__ import annotations

import gc
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from utils import evaluation as ev
from utils.dataset import create_dataloader
from utils.preprocessing import scale_features
from utils.seed import set_seed
from utils.windowing import last_window_xy, window_xy

# Untuned baseline. Window 30 matches the usual C-MAPSS sequence length.
# 1 encoder layer, d_model=32, 4 heads, AdamW, MSE. Full 100 epochs.
BASELINE_TRANSFORMER = {
    "window_size": 30,
    "d_model": 32,
    "nhead": 4,
    "n_layers": 1,
    "dim_feedforward": 64,
    "dropout": 0.0,
    "epochs": 100,
    "batch_size": 32,
    "grad_accum": 1,
    "lr": 1e-3,
    "warmup_epochs": 0,
    "weight_decay": 0.0,
    "optimizer": "adamw",
    "loss": "mse",
    "grad_clip": None,
}


def get_device() -> torch.device:
    """Prefer CUDA (Colab GPU); fall back to CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def describe_baseline(device: torch.device | None = None) -> dict:
    """Printable snapshot of the untuned baseline + runtime device."""
    if device is None:
        device = get_device()
    info = dict(BASELINE_TRANSFORMER)
    info["device"] = str(device)
    info["torch"] = torch.__version__
    info["cuda_available"] = bool(torch.cuda.is_available())
    if device.type == "cuda":
        info["cuda_device"] = torch.cuda.get_device_name(device)
    else:
        info["cuda_device"] = None
    return info


def _sinusoidal_pe(max_len, d_model):
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class RULTransformer(nn.Module):
    """Encoder-only Transformer: last timestep → linear RUL.

    ``d_model`` accepts either a single int (uniform width across every
    encoder layer — the original behaviour) or a tuple/list of per-layer
    widths, e.g. ``(64, 32)`` for a 2-layer stack that narrows from 64 to
    32. When per-layer widths are given, its length must equal
    ``n_layers``, and a learned linear projection is inserted wherever the
    width changes from one layer to the next (residual/attention math
    requires each layer's input and output to share one width, so a plain
    ``nn.TransformerEncoder`` — one shared layer template — cannot express
    different widths per layer on its own).
    """

    def __init__(
        self,
        n_features,
        d_model=32,
        nhead=4,
        n_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_len=128,
    ):
        super().__init__()
        nhead = int(nhead)
        n_layers = int(n_layers)
        if n_layers < 1:
            raise ValueError("need at least one encoder layer")

        if isinstance(d_model, (tuple, list)):
            dims = [int(d) for d in d_model]
            if len(dims) != n_layers:
                raise ValueError(
                    f"len(d_model)={len(dims)} must equal n_layers={n_layers}"
                )
        else:
            dims = [int(d_model)] * n_layers

        for d in dims:
            if d % nhead != 0:
                raise ValueError(
                    f"each d_model ({d}) must be divisible by nhead={nhead}"
                )

        self.dims = dims
        self.d_model = dims[0]          # width the input is projected to
        self.proj = nn.Linear(int(n_features), dims[0])
        self.register_buffer(
            "pe", _sinusoidal_pe(int(max_len), dims[0]), persistent=False,
        )

        layers, projections = [], []
        prev_dim = dims[0]
        for d in dims:
            layers.append(nn.TransformerEncoderLayer(
                d_model=d, nhead=nhead, dim_feedforward=int(dim_feedforward),
                dropout=float(dropout), batch_first=True,
            ))
            projections.append(
                nn.Linear(prev_dim, d) if prev_dim != d else nn.Identity()
            )
            prev_dim = d
        self.layers = nn.ModuleList(layers)
        self.projections = nn.ModuleList(projections)

        self.fc = nn.Linear(dims[-1], 1)
        self._init_linear()

    def _init_linear(self):
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.xavier_uniform_(self.fc.weight)
        if self.fc.bias is not None:
            nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        # x: (B, T, F)
        h = self.proj(x) * math.sqrt(self.d_model)
        t = x.size(1)
        h = h + self.pe[:t].unsqueeze(0)
        for layer, proj in zip(self.layers, self.projections):
            h = proj(h)      # reshape to this layer's width (no-op if unchanged)
            h = layer(h)
        return self.fc(h[:, -1, :])


class FittedTransformer:
    """Predict-wrapper so ``utils.evaluation.evaluate_split`` works on windows."""

    def __init__(
        self, model, device, history: pd.DataFrame, scaler=None,
        best_epoch=None, best_val_rmse=None, stopped_epoch=None,
    ):
        self.model = model
        self.device = device
        self.history = history
        self.scaler = scaler
        # Set only when fit_eval ran with early_stopping=True (else None).
        self.best_epoch = best_epoch
        self.best_val_rmse = best_val_rmse
        self.stopped_epoch = stopped_epoch

    def predict(self, X):
        return predict_numpy(self.model, X, self.device)


@torch.no_grad()
def _split_rmse(model, loader, device) -> float:
    model.eval()
    sq, n = 0.0, 0
    non_blocking = device.type == "cuda"
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=non_blocking)
        yb = yb.to(device, non_blocking=non_blocking)
        pred = model(xb).squeeze(-1)
        sq += torch.sum((pred - yb) ** 2).item()
        n += int(yb.numel())
    return float(np.sqrt(sq / max(n, 1)))


@torch.no_grad()
def predict_numpy(model, X, device, batch_size=256) -> np.ndarray:
    """Batched prediction. A single unbatched forward pass over the whole
    array can OOM easily for a Transformer, since self-attention memory
    scales with sequence length squared — worse than an LSTM's linear
    scaling for the same-size input, so batching matters even more here."""
    model.eval()
    X = np.asarray(X, dtype=np.float32)
    outs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        outs.append(model(xb).squeeze(-1).detach().cpu().numpy())
    return np.concatenate(outs) if outs else np.array([], dtype=np.float32)


def best_epoch_from_history(history: pd.DataFrame) -> dict:
    if history is None or len(history) == 0:
        raise ValueError("empty epoch history")
    if history["val_RMSE"].isna().all():
        raise ValueError("diverged: all val_RMSE are NaN")
    idx = int(history["val_RMSE"].idxmin())
    row = history.loc[idx]
    n = int(len(history))
    best_epoch = int(row["epoch"])
    return {
        "best_epoch": best_epoch,
        "best_val_RMSE": float(row["val_RMSE"]),
        "best_train_RMSE": float(row["train_RMSE"]),
        "n_epochs": n,
        "final_val_RMSE": float(history["val_RMSE"].iloc[-1]),
        "final_train_RMSE": float(history["train_RMSE"].iloc[-1]),
        "val_RMSE_rise_after_best": float(
            history["val_RMSE"].iloc[-1] - row["val_RMSE"]
        ),
        "epochs_after_best": n - best_epoch,
    }


def plot_epoch_curve(history, name="", best_epoch=None, ax=None, figsize=(8, 4)):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    ax.plot(history["epoch"], history["train_RMSE"],
            color="#2f855a", label="train RMSE")
    ax.plot(history["epoch"], history["val_RMSE"],
            color="#2b6cb0", label="val RMSE")
    if best_epoch is None:
        best_epoch = int(history.loc[history["val_RMSE"].idxmin(), "epoch"])
    ax.axvline(best_epoch, color="#c53030", ls="--", lw=1.2,
               label=f"best val @ epoch {best_epoch}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("RMSE")
    ax.set_title(
        f"{name}: Transformer RMSE by epoch" if name else
        "Transformer RMSE by epoch"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


def _filled_or_default(name, value, default, cast):
    if value is ...:
        raise ValueError(
            f"fill {name} from the previous sweep, then re-run this cell"
        )
    if value is None:
        return None if default is None else cast(default)
    return cast(value)


def _make_optimizer(name, parameters, lr, weight_decay, momentum=0.0):
    if name == "adam":
        return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(
            parameters, lr=lr, weight_decay=weight_decay, momentum=float(momentum),
        )
    raise ValueError(
        f"unsupported optimizer {name!r}; expected 'adam', 'adamw', or 'sgd'"
    )


def fit_eval(
    train_df,
    val_df,
    feature_cols,
    target="RUL",
    method=None,
    random_state=42,
    device=None,
    window_size=None,
    d_model=None,
    nhead=None,
    n_layers=None,
    dim_feedforward=None,
    dropout=None,
    epochs=None,
    batch_size=None,
    grad_accum=None,
    lr=None,
    warmup_epochs=None,
    weight_decay=None,
    optimizer=None,
    momentum=0.0,
    grad_clip=None,
    early_stopping=False,
    patience=None,
    min_delta=0.0,
    log_every=0,
):
    """
    Scale (train-fit), window, fit the baseline Transformer, score train + val.

    Full ``epochs`` budget unless ``early_stopping=True``.
    ``early_stopping=True`` snapshots the weights of the best-validation-RMSE
    epoch and restores them at the end, so the returned model (and its
    metrics) are the best epoch, not the last one. ``patience=None`` means
    checkpoint-only (never stop early, still run every epoch); an int stops
    after that many epochs without a val-RMSE improvement of at least
    ``min_delta``. Default ``early_stopping=False`` leaves behaviour unchanged.
    ``warmup_epochs`` linearly ramps LR from 0; 0 means no warmup.
    ``grad_accum`` is the number of micro-batches per optimizer step.
    ``grad_clip`` is max grad-norm; omitted / ``None`` means no clipping.
    """
    if device is None:
        device = get_device()
    window_size = _filled_or_default(
        "window_size", window_size, BASELINE_TRANSFORMER["window_size"], int,
    )
    if isinstance(d_model, (tuple, list)):
        d_model = tuple(int(d) for d in d_model)   # per-layer widths, e.g. (64, 32)
    else:
        d_model = _filled_or_default(
            "d_model", d_model, BASELINE_TRANSFORMER["d_model"], int,
        )
    nhead = _filled_or_default("nhead", nhead, BASELINE_TRANSFORMER["nhead"], int)
    n_layers = _filled_or_default(
        "n_layers", n_layers, BASELINE_TRANSFORMER["n_layers"], int,
    )
    dropout = _filled_or_default(
        "dropout", dropout, BASELINE_TRANSFORMER["dropout"], float,
    )
    epochs = _filled_or_default("epochs", epochs, BASELINE_TRANSFORMER["epochs"], int)
    batch_size = _filled_or_default(
        "batch_size", batch_size, BASELINE_TRANSFORMER["batch_size"], int,
    )
    grad_accum = _filled_or_default(
        "grad_accum", grad_accum, BASELINE_TRANSFORMER["grad_accum"], int,
    )
    lr = _filled_or_default("lr", lr, BASELINE_TRANSFORMER["lr"], float)
    warmup_epochs = _filled_or_default(
        "warmup_epochs", warmup_epochs, BASELINE_TRANSFORMER["warmup_epochs"], int,
    )
    weight_decay = _filled_or_default(
        "weight_decay", weight_decay, BASELINE_TRANSFORMER["weight_decay"], float,
    )
    if optimizer is ...:
        raise ValueError("fill optimizer from the previous sweep")
    optimizer = str(
        BASELINE_TRANSFORMER["optimizer"] if optimizer is None else optimizer
    ).lower()
    if grad_clip is ...:
        raise ValueError("fill grad_clip from the previous sweep")
    if dim_feedforward is ...:
        raise ValueError("fill dim_feedforward from the previous sweep")
    if dim_feedforward is None:
        last_dim = d_model[-1] if isinstance(d_model, tuple) else d_model
        dim_feedforward = int(2 * last_dim)
    else:
        dim_feedforward = int(dim_feedforward)
    grad_accum = max(1, int(grad_accum))

    set_seed(random_state)
    tr_s, va_s, scaler = scale_features(
        train_df, val_df, method=method, feature_cols=list(feature_cols),
    )
    X_tr, y_tr = window_xy(tr_s, feature_cols, window_size, target)
    X_va, y_va = window_xy(va_s, feature_cols, window_size, target)

    train_loader, _, _ = create_dataloader(
        X_tr, y_tr, batch_size, shuffle=True, seed=random_state,
    )
    tr_eval, _, _ = create_dataloader(
        X_tr, y_tr, batch_size, shuffle=False, seed=random_state,
    )
    va_eval, _, _ = create_dataloader(
        X_va, y_va, batch_size, shuffle=False, seed=random_state,
    )

    model = RULTransformer(
        n_features=len(feature_cols),
        d_model=d_model,
        nhead=nhead,
        n_layers=n_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
    ).to(device)
    opt = _make_optimizer(
        optimizer, model.parameters(), lr, weight_decay, momentum=momentum or 0.0,
    )
    loss_fn = nn.MSELoss()
    non_blocking = device.type == "cuda"
    base_lr = float(lr)

    hist_rows = []
    t0 = time.perf_counter()
    diverged = False

    best_val_rmse = float("inf")
    best_state = None
    best_epoch = None
    patience_counter = 0
    min_delta = float(min_delta or 0.0)

    for epoch in range(1, epochs + 1):
        if warmup_epochs > 0:
            scale = min(1.0, epoch / float(warmup_epochs))
        else:
            scale = 1.0
        for pg in opt.param_groups:
            pg["lr"] = base_lr * scale

        model.train()
        opt.zero_grad(set_to_none=True)
        n_batches = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=non_blocking)
            yb = yb.to(device, non_blocking=non_blocking)
            pred = model(xb).squeeze(-1)
            loss = loss_fn(pred, yb) / grad_accum
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            n_batches += 1
            if n_batches % grad_accum == 0:
                if grad_clip is not None and float(grad_clip) > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                opt.step()
                opt.zero_grad(set_to_none=True)
        if not diverged and n_batches % grad_accum != 0:
            if grad_clip is not None and float(grad_clip) > 0:
                nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            opt.step()
            opt.zero_grad(set_to_none=True)

        if diverged:
            tr_rmse = float("nan")
            va_rmse = float("nan")
        else:
            tr_rmse = _split_rmse(model, tr_eval, device)
            va_rmse = _split_rmse(model, va_eval, device)
        hist_rows.append({
            "epoch": epoch,
            "train_RMSE": tr_rmse,
            "val_RMSE": va_rmse,
        })

        if early_stopping:
            if np.isfinite(va_rmse) and va_rmse < best_val_rmse - min_delta:
                best_val_rmse = va_rmse
                best_epoch = epoch
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
                patience_counter = 0
            else:
                patience_counter += 1

        if log_every and epoch % int(log_every) == 0:
            print(f"  epoch {epoch:3d}/{epochs}  train_RMSE={tr_rmse:.4f}  "
                  f"val_RMSE={va_rmse:.4f}")
        if not (np.isfinite(tr_rmse) and np.isfinite(va_rmse)):
            diverged = True
            if not (log_every and epoch % int(log_every) == 0):
                print(f"  epoch {epoch:3d}/{epochs}  train_RMSE=nan  "
                      f"val_RMSE=nan  (diverged)")
            break

        if early_stopping and patience is not None and patience_counter >= int(patience):
            print(f"  early stop at epoch {epoch} "
                  f"(no improvement for {int(patience)} epochs)")
            break

    stopped_epoch = len(hist_rows)
    restored = False
    if early_stopping and best_state is not None:
        model.load_state_dict(best_state)
        restored = True
        print(f"  restored best weights from epoch {best_epoch} "
              f"(val_RMSE={best_val_rmse:.4f}); ran {stopped_epoch} epochs")

    train_time = time.perf_counter() - t0
    history = pd.DataFrame(hist_rows)
    bundle = FittedTransformer(
        model, device, history, scaler=scaler,
        best_epoch=best_epoch if restored else None,
        best_val_rmse=best_val_rmse if restored else None,
        stopped_epoch=stopped_epoch,
    )
    last = hist_rows[-1] if hist_rows else None
    n_features = int(len(feature_cols))
    # With restored best weights the model is valid even if the last epoch
    # diverged, so score it instead of returning NaN.
    if not restored and (last is None or not (
        np.isfinite(last["train_RMSE"]) and np.isfinite(last["val_RMSE"])
    )):
        metrics = {
            "train_RMSE": float("nan"),
            "val_RMSE": float("nan"),
            "train_MAE": float("nan"),
            "val_MAE": float("nan"),
            "train_R2": float("nan"),
            "val_R2": float("nan"),
            "val_Adj_R2": float("nan"),
            "n_features": n_features,
        }
    else:
        try:
            metrics = ev.evaluate_split(
                bundle, X_tr, y_tr, X_va, y_va, n_features=n_features,
            )
            if not (
                np.isfinite(metrics.get("val_RMSE", np.nan))
                and np.isfinite(metrics.get("train_RMSE", np.nan))
            ):
                raise ValueError("non-finite metrics")
        except (ValueError, FloatingPointError):
            metrics = {
                "train_RMSE": float("nan"),
                "val_RMSE": float("nan"),
                "train_MAE": float("nan"),
                "val_MAE": float("nan"),
                "train_R2": float("nan"),
                "val_R2": float("nan"),
                "val_Adj_R2": float("nan"),
                "n_features": n_features,
            }
    return bundle, metrics, train_time


def prefer_simpler(rmse_before, rmse_after, tol_frac=0.002):
    return ev.prefer_simpler(rmse_before, rmse_after, tol_frac=tol_frac)


def investigate_flagged_features(
    train_df, val_df, feature_cols, candidates, tol_frac=0.002, target="RUL",
    method=None, random_state=42, device=None, verbose=True,
):
    return ev.investigate_flagged_features(
        train_df, val_df, feature_cols, candidates,
        fit_fn=fit_eval, tol_frac=tol_frac, target=target, verbose=verbose,
        method=method, random_state=random_state, device=device,
    )


def forward_validation(
    train_df, val_df, kept_features, removed_features, target="RUL",
    tol_frac=0.002, method=None, random_state=42, device=None, verbose=True,
):
    return ev.forward_validation(
        train_df, val_df, kept_features, removed_features,
        fit_fn=fit_eval, target=target, tol_frac=tol_frac, verbose=verbose,
        method=method, random_state=random_state, device=device,
    )


def scaling_sweep(
    train_df, val_df, feature_cols, methods=None, target="RUL",
    random_state=42, device=None,
):
    return ev.scaling_sweep(
        train_df, val_df, feature_cols,
        fit_fn=fit_eval, methods=methods, target=target,
        prefer_method="standard", random_state=random_state, device=device,
    )


def compare_clip_rul(
    trd_raw, vad_raw, trd, vad, feature_cols, *, ds, tracker,
    random_state, device,
):
    from IPython.display import display

    _, m_raw, _ = fit_eval(
        trd_raw, vad_raw, feature_cols, method=None,
        random_state=random_state, device=device,
    )
    _, m_clip, _ = fit_eval(
        trd, vad, feature_cols, method=None,
        random_state=random_state, device=device,
    )
    display(pd.DataFrame({"raw RUL": m_raw, "clipped@125": m_clip}).T[
        ["val_RMSE", "val_MAE", "val_R2", "val_Adj_R2"]])
    print("raw :", ev.format_metrics(m_raw))
    print("clip:", ev.format_metrics(m_clip))
    tracker.log(ds, "E1 raw RUL (no clip)", m_raw,
                hypothesis="Raw linear label is well-posed",
                decision="Reject")
    tracker.log(ds, "E2 clipped RUL@125", m_clip,
                hypothesis="Piecewise-linear target matches degradation physics",
                decision=f"Accept (target for further {ds} Transformer work)")
    return m_raw, m_clip


def run_scaling_sweep(
    train_df, val_df, feature_cols, *, ds, tracker, methods, random_state, device,
):
    from IPython.display import display

    scale_report, scale_method = scaling_sweep(
        train_df, val_df, feature_cols,
        methods=methods, random_state=random_state, device=device,
    )
    display(scale_report)
    print(f"Locked scaling method: {scale_method!r}")
    best_row = scale_report.loc[scale_report["method"] == scale_method].iloc[0]
    tracker.log(
        ds, "E3 scaling sweep",
        {"train_RMSE": best_row["train_RMSE"], "val_RMSE": best_row["val_RMSE"],
         "val_MAE": best_row["val_MAE"], "val_R2": best_row["val_R2"],
         "n_features": int(best_row["n_features"])},
        hypothesis="Transformer typically needs feature scaling; sweep all shared scalers",
        decision=f"Lock method={scale_method!r}",
    )
    return scale_report, scale_method


def drop_readd_flagged(
    train_df, val_df, feature_cols, candidates, *, method, ds, tracker,
    random_state, device,
):
    from IPython.display import display

    inv = [c for c in candidates if c in feature_cols]
    if not inv:
        print(f"No INVESTIGATE_COLUMNS for {ds} still in the working set.")
        feats = list(feature_cols)
        inv_dropped, readded = [], []
        fwd_metrics = fit_eval(
            train_df, val_df, feats, method=method,
            random_state=random_state, device=device,
        )[1]
        display("No flagged columns to investigate.")
    else:
        inv_report, kept, inv_dropped = investigate_flagged_features(
            train_df, val_df, feature_cols, inv, method=method,
            random_state=random_state, device=device, verbose=True,
        )
        display(inv_report)
        feats, readded, fwd_hist, fwd_metrics = forward_validation(
            train_df, val_df, kept, inv_dropped, method=method,
            random_state=random_state, device=device, verbose=True,
        )
        display(pd.DataFrame(fwd_hist) if fwd_hist else "No removed features to re-test.")

    print(f"Working features ({len(feats)}): {feats}")
    print(ev.format_metrics(fwd_metrics))
    tracker.log(
        ds, "E4 drop/add-back flagged", fwd_metrics,
        hypothesis="Flagged columns within tol can be dropped for simplicity",
        decision=(f"Dropped {inv_dropped if inv_dropped else 'none'}; "
                  f"re-added {readded if readded else 'none'}; p={len(feats)}"),
    )
    return feats, inv_dropped, readded, fwd_metrics


def run_baseline(
    train_df, val_df, feature_cols, *, method, ds, tracker, art,
    random_state, device, log_every=20,
):
    import matplotlib.pyplot as plt
    from IPython.display import display

    bundle, m_base, t_base = fit_eval(
        train_df, val_df, feature_cols, method=method,
        random_state=random_state, device=device, log_every=log_every,
    )
    print(ev.format_metrics(m_base))
    print(f"train_time_s={t_base:.2f}")
    hist = bundle.history
    curve = best_epoch_from_history(hist)
    print(f"best val RMSE={curve['best_val_RMSE']:.4f} at epoch {curve['best_epoch']}")
    print(f"final val RMSE (all {curve['n_epochs']} epochs)={curve['final_val_RMSE']:.4f}")
    print(f"val RMSE rise after best={curve['val_RMSE_rise_after_best']:+.4f}  "
          f"epochs_after_best={curve['epochs_after_best']}")

    fig, ax = plt.subplots(figsize=(8, 4))
    plot_epoch_curve(hist, name=ds, best_epoch=curve["best_epoch"], ax=ax)
    fig.tight_layout()
    fig.savefig(art / "plots" / f"tfm_baseline_eval_curve_{ds}.png", dpi=110)
    plt.show()

    tr_s, va_s, _ = scale_features(
        train_df, val_df, method=method, feature_cols=list(feature_cols),
    )
    X_va, y_va = window_xy(
        va_s, feature_cols, BASELINE_TRANSFORMER["window_size"],
    )
    pred = bundle.predict(X_va)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ev.plot_pred_vs_actual(y_va, pred, name=f"{ds} Transformer baseline", ax=ax[0])
    ev.plot_residuals(y_va, pred, name=f"{ds} Transformer baseline", ax=ax[1])
    plt.tight_layout()
    plt.show()

    tracker.log(
        ds, "E5 Transformer baseline", m_base,
        hypothesis="Encoder-only Transformer with sinusoidal PE is the untuned baseline",
        decision="",
        notes=(f"best_val_RMSE={curve['best_val_RMSE']:.4f} @ epoch "
               f"{curve['best_epoch']}/{curve['n_epochs']}"),
        train_time_s=t_base,
    )
    display(tracker.summary(ds))


def compare_regime_std(
    train_df, val_df, feature_cols, sensor_cols, *, ds, tracker,
    random_state, device, n_regimes=6,
):
    from IPython.display import display
    from utils.preprocessing import RegimeStandardizer

    sensor_feats = [c for c in sensor_cols if c in feature_cols]
    _, m_noreg, _ = fit_eval(
        train_df, val_df, feature_cols, method=None,
        random_state=random_state, device=device,
    )
    rs = RegimeStandardizer(n_regimes=n_regimes, seed=random_state).fit(
        train_df, sensor_feats
    )
    trd_reg = rs.transform(train_df)
    vad_reg = rs.transform(val_df)
    base_reg = list(sensor_feats)
    _, m_reg, _ = fit_eval(
        trd_reg, vad_reg, base_reg, method=None,
        random_state=random_state, device=device,
    )
    display(pd.DataFrame({"no regime-std": m_noreg, "regime-std": m_reg}).T[
        ["val_RMSE", "val_MAE", "val_R2", "n_features"]])
    use_regime = m_reg["val_RMSE"] < m_noreg["val_RMSE"]
    if use_regime:
        out_trd, out_vad, out_feats = trd_reg, vad_reg, base_reg
        regime_std = rs
        decision = "Accept regime-std (adopt working frames + sensor-only features)"
    else:
        out_trd, out_vad, out_feats = train_df, val_df, list(feature_cols)
        regime_std = None
        decision = "Reject regime-std (keep raw clipped frames)"
    print(decision)
    print(f"Working features ({len(out_feats)}): {out_feats}")
    tracker.log(
        ds, "E2b regime-wise standardisation",
        m_reg if use_regime else m_noreg,
        hypothesis="Within-regime z-scoring unmasks the health signal",
        decision=decision,
    )
    return out_trd, out_vad, out_feats, regime_std


def _fit_kw(
    n_layers=None,
    d_model=None,
    nhead=None,
    window_size=None,
    lr=None,
    warmup_epochs=None,
    batch_size=None,
    grad_accum=None,
    weight_decay=None,
    dropout=None,
    grad_clip=None,
    dim_feedforward=None,
    optimizer=None,
    momentum=None,
):
    kw = {}
    if n_layers is not None:
        kw["n_layers"] = n_layers
    if d_model is not None:
        kw["d_model"] = d_model
    if nhead is not None:
        kw["nhead"] = nhead
    if window_size is not None:
        kw["window_size"] = window_size
    if lr is not None:
        kw["lr"] = lr
    if warmup_epochs is not None:
        kw["warmup_epochs"] = warmup_epochs
    if batch_size is not None:
        kw["batch_size"] = batch_size
    if grad_accum is not None:
        kw["grad_accum"] = grad_accum
    if weight_decay is not None:
        kw["weight_decay"] = weight_decay
    if dropout is not None:
        kw["dropout"] = dropout
    if grad_clip is not None or grad_clip is ...:
        kw["grad_clip"] = grad_clip
    if dim_feedforward is not None:
        kw["dim_feedforward"] = dim_feedforward
    if optimizer is not None and optimizer != "adamw":
        kw["optimizer"] = optimizer
    if momentum is not None:
        kw["momentum"] = momentum
    return kw


def _print_run(m, t, curve, n_params=None):
    print(ev.format_metrics(m))
    if n_params is None:
        print(f"train_time_s={t:.2f}")
    else:
        print(f"n_params={n_params}  train_time_s={t:.2f}")
    print(f"best val RMSE={curve['best_val_RMSE']:.4f} at epoch {curve['best_epoch']}")
    print(f"final val RMSE={curve['final_val_RMSE']:.4f}  "
          f"rise after best={curve['val_RMSE_rise_after_best']:+.4f}")


def _save_val_plot(art, stem, ds, title, series):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, hist in series:
        ax.plot(hist["epoch"], hist["val_RMSE"], label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val RMSE")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(art / "plots" / f"{stem}_{ds}.png", dpi=110)
    plt.show()


def _row_from(m, t, curve, **extra):
    rec = {
        "train_RMSE": float(m["train_RMSE"]),
        "val_RMSE": float(m["val_RMSE"]),
        "best_epoch": int(curve["best_epoch"]),
        "best_val_RMSE": float(curve["best_val_RMSE"]),
        "val_RMSE_rise_after_best": float(curve["val_RMSE_rise_after_best"]),
        "train_time_s": float(t),
    }
    rec.update(extra)
    return rec


def _try_fit(
    train_df, val_df, feature_cols, *, method, random_state, device, log_every,
    fit_kw, skip_nan=False, skip_label="",
):
    try:
        bundle, m, t = fit_eval(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            **fit_kw,
        )
    except ValueError:
        if skip_nan:
            print(f"skip {skip_label}: NaN (diverged)")
            return None
        raise
    if skip_nan and not (
        np.isfinite(m["val_RMSE"]) and np.isfinite(m["train_RMSE"])
    ):
        print(f"skip {skip_label}: NaN (diverged)")
        return None
    return bundle, m, t


def _finish_table(table, ds, kind, sort_keys, fmt_best, series, art, stem, title):
    from IPython.display import display

    print(f"\n{ds} — {kind} (lower val_RMSE is better)")
    display(table)
    if table.empty:
        print("No finite runs in this grid.")
        return
    best100 = table.sort_values(sort_keys).iloc[0]
    bestep = table.sort_values(["best_val_RMSE", *sort_keys[1:]]).iloc[0]
    print(f"Lowest epoch-100 val RMSE: {fmt_best(best100)}  "
          f"val_RMSE={best100['val_RMSE']:.4f}")
    print(f"Lowest best-epoch val RMSE: {fmt_best(bestep)}  "
          f"best_val_RMSE={bestep['best_val_RMSE']:.4f} "
          f"@ epoch {int(bestep['best_epoch'])}")
    _save_val_plot(art, stem, ds, title, series)


def arch_depth_sweep(
    train_df, val_df, feature_cols, *, ds, method, tracker, art, layers,
    random_state, device, log_every=20, d_model=None, nhead=None,
):
    """Encoder-layer sweep. ``layers`` is assigned in the notebook cell."""
    from IPython.display import display

    rows, histories = [], {}
    layers = tuple(layers)
    if not layers:
        print("No n_layers assigned.")
        return
    for n in layers:
        n = int(n)
        print(f"\n=== {ds}  Transformer n_layers={n} ===")
        fit_kw = _fit_kw(n_layers=n, d_model=d_model, nhead=nhead)
        bundle, m, t = fit_eval(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            **fit_kw,
        )
        curve = best_epoch_from_history(bundle.history)
        n_params = sum(p.numel() for p in bundle.model.parameters())
        rows.append(_row_from(m, t, curve, n_layers=n, n_params=int(n_params)))
        histories[n] = bundle.history
        _print_run(m, t, curve, n_params=n_params)
        tracker.log(
            ds, f"HP Transformer n_layers={n}", m,
            hypothesis="Holding d_model fixed, extra encoder layers improve val RMSE",
            decision="",
            notes=(f"best_val_RMSE={curve['best_val_RMSE']:.4f} @ epoch "
                   f"{curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )

        del bundle, m
        gc.collect()
        torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    lo, hi = min(layers), max(layers)
    print(f"\n{ds} — Transformer layers {lo}–{hi} (lower val_RMSE is better)")
    display(table)
    if table.empty:
        print("No finite runs in this grid.")
        return
    best100 = table.sort_values(["val_RMSE", "n_params"]).iloc[0]
    bestep = table.sort_values(["best_val_RMSE", "n_params"]).iloc[0]
    print(f"Lowest epoch-100 val RMSE: n_layers={int(best100['n_layers'])}  "
          f"val_RMSE={best100['val_RMSE']:.4f}")
    print(f"Lowest best-epoch val RMSE: n_layers={int(bestep['n_layers'])}  "
          f"best_val_RMSE={bestep['best_val_RMSE']:.4f} "
          f"@ epoch {int(bestep['best_epoch'])}")
    _save_val_plot(
        art, "tfm_arch_depth", ds,
        f"{ds}: Transformer layers {lo}–{hi}",
        [(f"n_layers={k}", h) for k, h in histories.items()],
    )


def arch_width_sweep(
    train_df, val_df, feature_cols, *, ds, method, tracker, art, d_models,
    n_layers=None, random_state, device, log_every=20, nhead=None,
):
    """d_model sweep.

    ``d_models`` entries can be plain ints (uniform width; ``n_layers`` is
    then required, same as before) OR tuples/lists giving a different
    width per layer, e.g. ``(64, 32)`` — in that case ``n_layers`` is
    inferred from each tuple's own length and does not need to be set.
    Mixing both forms in the same ``d_models`` list is fine.
    """
    from IPython.display import display

    rows, histories = [], {}
    for d in d_models:
        if isinstance(d, (tuple, list)):
            d = tuple(int(x) for x in d)
            layers_this = len(d)
            label = str(d)
        else:
            if n_layers is None or n_layers is ...:
                raise ValueError(
                    "fill n_layers from Architecture 1, then re-run this cell "
                    "(or pass per-layer tuples in d_models instead)"
                )
            d = int(d)
            layers_this = int(n_layers)
            label = str(d)

        print(f"\n=== {ds}  {layers_this}-layer  d_model={label} ===")
        fit_kw = _fit_kw(n_layers=layers_this, d_model=d, nhead=nhead)
        bundle, m, t = fit_eval(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            **fit_kw,
        )
        curve = best_epoch_from_history(bundle.history)
        n_params = sum(p.numel() for p in bundle.model.parameters())
        rows.append(_row_from(
            m, t, curve, n_layers=layers_this, d_model=label, n_params=int(n_params),
        ))
        histories[label] = bundle.history
        _print_run(m, t, curve, n_params=n_params)
        tracker.log(
            ds, f"HP Transformer d_model={label}", m,
            hypothesis=(f"With {layers_this} encoder layers, a different d_model "
                       "shape improves val RMSE"),
            decision="",
            notes=(f"n_layers={layers_this}  d_model={label}  "
                   f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )

        del bundle, m
        gc.collect()
        torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    print(f"\n{ds} — Transformer d_model sweep (lower val_RMSE is better)")
    display(table)
    if table.empty:
        print("No finite runs in this grid.")
        return
    best100 = table.sort_values(["val_RMSE", "n_params"]).iloc[0]
    bestep = table.sort_values(["best_val_RMSE", "n_params"]).iloc[0]
    print(f"Lowest epoch-100 val RMSE: d_model={best100['d_model']}  "
          f"val_RMSE={best100['val_RMSE']:.4f}")
    print(f"Lowest best-epoch val RMSE: d_model={bestep['d_model']}  "
          f"best_val_RMSE={bestep['best_val_RMSE']:.4f} "
          f"@ epoch {int(bestep['best_epoch'])}")
    _save_val_plot(
        art, "tfm_arch_width", ds, f"{ds}: Transformer d_model sweep",
        [(f"d_model={k}", h) for k, h in histories.items()],
    )


def window_sweep(
    train_df, val_df, feature_cols, *, ds, method, tracker, art, windows,
    n_layers, d_model, random_state, device, log_every=20,
):
    """Window-length sweep. ``windows``, ``n_layers``, ``d_model`` are assigned in the cell."""
    rows, histories = [], {}
    for w in windows:
        print(f"\n=== {ds}  window_size={w}  n_layers={n_layers}  d_model={d_model} ===")
        fit_kw = _fit_kw(
            n_layers=n_layers, d_model=d_model, window_size=int(w),
        )
        bundle, m, t = fit_eval(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            **fit_kw,
        )
        curve = best_epoch_from_history(bundle.history)
        rows.append(_row_from(m, t, curve, window_size=int(w)))
        histories[int(w)] = bundle.history
        _print_run(m, t, curve)
        tracker.log(
            ds, f"HP Transformer window={w}", m,
            hypothesis="A different window length improves val RMSE",
            decision="",
            notes=(f"n_layers={n_layers}  d_model={d_model}  "
                   f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )
        del bundle, m
        gc.collect()
        torch.cuda.empty_cache()
    table = pd.DataFrame(rows)
    _finish_table(
        table, ds, "window-size sweep",
        ["val_RMSE", "window_size"],
        lambda r: f"window_size={int(r['window_size'])}",
        [(f"window={w}", histories[int(w)]) for w in windows],
        art, "tfm_window",
        f"{ds}: Transformer window  n_layers={n_layers} d_model={d_model}",
    )


def hp_lr_sweep(
    train_df, val_df, feature_cols, *, ds, method, tracker, art, lr_grid,
    random_state, device, n_layers=None, d_model=None, window_size=None,
    optimizer=None, momentum=None, log_every=20,
):
    opt_label = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD"}.get(
        str(optimizer).lower(), "AdamW"
    ) if optimizer else "AdamW"
    print(f"{ds}  n_layers={n_layers}  d_model={d_model}  window_size={window_size}")
    print(f"lr grid: {list(lr_grid)}")
    rows, histories = [], {}
    for lr in lr_grid:
        print(f"\n=== {ds}  {opt_label}  lr={lr:g} ===")
        fit_kw = _fit_kw(
            n_layers=n_layers, d_model=d_model, window_size=window_size,
            lr=float(lr), optimizer=optimizer, momentum=momentum,
        )
        bundle, m, t = fit_eval(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            **fit_kw,
        )
        histories[lr] = bundle.history
        try:
            curve = best_epoch_from_history(bundle.history)
        except ValueError as e:
            print(f"skip lr={lr:g}: {e}")
            del bundle, m
            gc.collect()
            torch.cuda.empty_cache()
            continue
        rows.append(_row_from(m, t, curve, lr=float(lr)))
        _print_run(m, t, curve)
        tracker.log(
            ds, f"{opt_label} lr={lr:g}", m,
            hypothesis=f"A different {opt_label} learning rate improves val RMSE",
            decision="",
            notes=(f"n_layers={n_layers}  window_size={window_size}  "
                   f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )
        del bundle, m
        gc.collect()
        torch.cuda.empty_cache()
    table = pd.DataFrame(rows)
    _finish_table(
        table, ds, f"{opt_label} learning-rate sweep",
        ["val_RMSE", "lr"], lambda r: f"lr={r['lr']:g}",
        [(f"lr={lr:g}", histories[lr]) for lr in lr_grid if lr in histories],
        art, f"tfm_{opt_label.lower()}_lr", f"{ds}: {opt_label} lr  n_layers={n_layers}",
    )


def hp_warmup_sweep(
    train_df, val_df, feature_cols, *, ds, method, tracker, art, warmup_grid,
    random_state, device, n_layers=None, d_model=None, window_size=None,
    lr=None, optimizer=None, momentum=None, log_every=20,
):
    opt_label = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD"}.get(
        str(optimizer).lower(), "AdamW"
    ) if optimizer else "AdamW"
    print(f"{ds}  n_layers={n_layers}  d_model={d_model}  lr={lr}")
    print(f"warmup_epochs grid: {tuple(warmup_grid)}")
    rows, histories = [], {}
    for w in warmup_grid:
        w = int(w)
        print(f"\n=== {ds}  {opt_label}  warmup_epochs={w} ===")
        fit_kw = _fit_kw(
            n_layers=n_layers, d_model=d_model, window_size=window_size,
            lr=lr, warmup_epochs=w, optimizer=optimizer, momentum=momentum,
        )
        bundle, m, t = fit_eval(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            **fit_kw,
        )
        curve = best_epoch_from_history(bundle.history)
        rows.append(_row_from(m, t, curve, warmup_epochs=w))
        histories[w] = bundle.history
        _print_run(m, t, curve)
        tracker.log(
            ds, f"{opt_label} warmup_epochs={w}", m,
            hypothesis=f"Linear LR warmup improves {opt_label} Transformer val RMSE",
            decision="",
            notes=(f"lr={lr}  best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )
        del bundle, m
        gc.collect()
        torch.cuda.empty_cache()
    table = pd.DataFrame(rows)
    _finish_table(
        table, ds, f"{opt_label} warmup sweep",
        ["val_RMSE", "warmup_epochs"],
        lambda r: f"warmup_epochs={int(r['warmup_epochs'])}",
        [(f"warmup={w}", histories[int(w)]) for w in warmup_grid],
        art, f"tfm_{opt_label.lower()}_warmup", f"{ds}: {opt_label} warmup  n_layers={n_layers}",
    )


def hp_clip_sweep(
    train_df, val_df, feature_cols, *, ds, method, tracker, art, clip_grid,
    random_state, device, n_layers=None, d_model=None, window_size=None,
    lr=None, warmup_epochs=None, optimizer=None, momentum=None, log_every=20,
):
    from IPython.display import display

    opt_label = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD"}.get(
        str(optimizer).lower(), "AdamW"
    ) if optimizer else "AdamW"
    print(f"{ds}  n_layers={n_layers}  d_model={d_model}  lr={lr}  "
          f"warmup_epochs={warmup_epochs}")
    print(f"grad_clip grid: {tuple(clip_grid)}")
    rows, histories = [], {}
    for clip in clip_grid:
        show = "off" if clip is None else f"{clip:g}"
        print(f"\n=== {ds}  {opt_label}  grad_clip={show} ===")
        fit_kw = _fit_kw(
            n_layers=n_layers, d_model=d_model, window_size=window_size,
            lr=lr, optimizer=optimizer, momentum=momentum, warmup_epochs=warmup_epochs, grad_clip=clip,
        )
        bundle, m, t = fit_eval(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            **fit_kw,
        )
        curve = best_epoch_from_history(bundle.history)
        rows.append(_row_from(
            m, t, curve, grad_clip=("off" if clip is None else float(clip)),
        ))
        histories[show] = bundle.history
        _print_run(m, t, curve)
        tracker.log(
            ds, f"{opt_label} grad_clip={show}", m,
            hypothesis=f"Gradient clipping stabilizes {opt_label} Transformer training",
            decision="",
            notes=(f"lr={lr}  best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )
        del bundle, m
        gc.collect()
        torch.cuda.empty_cache()
    table = pd.DataFrame(rows)
    print(f"\n{ds} — {opt_label} grad-clip sweep (lower val_RMSE is better)")
    display(table)
    if table.empty:
        print("No finite runs in this grid.")
        return
    bestep = table.sort_values(["best_val_RMSE"]).iloc[0]
    print(f"Lowest best-epoch val RMSE: grad_clip={bestep['grad_clip']}  "
          f"best_val_RMSE={bestep['best_val_RMSE']:.4f} "
          f"@ epoch {int(bestep['best_epoch'])}")
    _save_val_plot(
        art, f"tfm_{opt_label.lower()}_clip", ds,
        f"{ds}: {opt_label} grad clip  n_layers={n_layers}",
        [(f"clip={k}", h) for k, h in histories.items()],
    )


def hp_batch_sweep(
    train_df, val_df, feature_cols, *, ds, method, tracker, art, batch_sizes,
    random_state, device, n_layers=None, d_model=None, window_size=None,
    lr=None, warmup_epochs=None, grad_clip=None, optimizer=None, momentum=None,
    log_every=20,
):
    opt_label = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD"}.get(
        str(optimizer).lower(), "AdamW"
    ) if optimizer else "AdamW"
    print(f"{ds}  n_layers={n_layers}  d_model={d_model}  lr={lr}")
    print(f"batch sizes: {tuple(batch_sizes)}")
    rows, histories = [], {}
    for bs in batch_sizes:
        print(f"\n=== {ds}  {opt_label}  batch_size={bs} ===")
        fit_kw = _fit_kw(
            n_layers=n_layers, d_model=d_model, window_size=window_size,
            lr=lr, warmup_epochs=warmup_epochs, grad_clip=grad_clip, optimizer=optimizer,
            momentum=momentum, batch_size=int(bs),
        )
        bundle, m, t = fit_eval(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            **fit_kw,
        )
        curve = best_epoch_from_history(bundle.history)
        rows.append(_row_from(m, t, curve, batch_size=int(bs)))
        histories[int(bs)] = bundle.history
        _print_run(m, t, curve)
        tracker.log(
            ds, f"{opt_label} batch_size={bs}", m,
            hypothesis="With LR locked, a different batch size improves val RMSE",
            decision="",
            notes=(f"lr={lr}  best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )
        del bundle, m
        gc.collect()
        torch.cuda.empty_cache()
    table = pd.DataFrame(rows)
    _finish_table(
        table, ds, f"{opt_label} batch-size sweep",
        ["val_RMSE", "batch_size"],
        lambda r: f"batch_size={int(r['batch_size'])}",
        [(f"batch={bs}", histories[int(bs)]) for bs in batch_sizes],
        art, f"tfm_{opt_label.lower()}_batch", f"{ds}: {opt_label} batch size  n_layers={n_layers}",
    )


def hp_accum_sweep(
    train_df, val_df, feature_cols, *, ds, method, tracker, art, accum_grid,
    random_state, device, n_layers=None, d_model=None, window_size=None,
    lr=None, warmup_epochs=None, grad_clip=None, batch_size=None, optimizer=None,
    momentum=None, log_every=20,
):
    opt_label = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD"}.get(
        str(optimizer).lower(), "AdamW"
    ) if optimizer else "AdamW"
    print(f"{ds}  n_layers={n_layers}  batch_size={batch_size}  lr={lr}")
    print(f"grad_accum grid: {tuple(accum_grid)}")
    rows, histories = [], {}
    for a in accum_grid:
        a = int(a)
        print(f"\n=== {ds}  {opt_label}  grad_accum={a} ===")
        fit_kw = _fit_kw(
            n_layers=n_layers, d_model=d_model, window_size=window_size,
            lr=lr, warmup_epochs=warmup_epochs, grad_clip=grad_clip, optimizer=optimizer,
            momentum=momentum, batch_size=batch_size, grad_accum=a,
        )
        bundle, m, t = fit_eval(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            **fit_kw,
        )
        curve = best_epoch_from_history(bundle.history)
        rows.append(_row_from(m, t, curve, grad_accum=a))
        histories[a] = bundle.history
        _print_run(m, t, curve)
        tracker.log(
            ds, f"{opt_label} grad_accum={a}", m,
            hypothesis=f"Gradient accumulation improves {opt_label} Transformer val RMSE",
            decision="",
            notes=(f"batch_size={batch_size}  "
                   f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )
        del bundle, m
        gc.collect()
        torch.cuda.empty_cache()
    table = pd.DataFrame(rows)
    _finish_table(
        table, ds, f"{opt_label} grad-accum sweep",
        ["val_RMSE", "grad_accum"],
        lambda r: f"grad_accum={int(r['grad_accum'])}",
        [(f"accum={a}", histories[int(a)]) for a in accum_grid],
        art, f"tfm_{opt_label.lower()}_accum", f"{ds}: {opt_label} grad accum  n_layers={n_layers}",
    )


def hp_dropout_sweep(
    train_df, val_df, feature_cols, *, ds, method, tracker, art, dropouts,
    random_state, device, n_layers=None, d_model=None, window_size=None,
    lr=None, warmup_epochs=None, grad_clip=None, batch_size=None,
    grad_accum=None, optimizer=None, momentum=None, log_every=20,
):
    opt_label = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD"}.get(
        str(optimizer).lower(), "AdamW"
    ) if optimizer else "AdamW"
    print(f"{ds}  n_layers={n_layers}  lr={lr}  batch_size={batch_size}")
    print(f"dropout grid: {tuple(dropouts)}")
    rows, histories = [], {}
    for d in dropouts:
        print(f"\n=== {ds}  {opt_label}  dropout={d:g} ===")
        fit_kw = _fit_kw(
            n_layers=n_layers, d_model=d_model, window_size=window_size,
            lr=lr, warmup_epochs=warmup_epochs, grad_clip=grad_clip, optimizer=optimizer,
            momentum=momentum, batch_size=batch_size, grad_accum=grad_accum, dropout=float(d),
        )
        bundle, m, t = fit_eval(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            **fit_kw,
        )
        curve = best_epoch_from_history(bundle.history)
        rows.append(_row_from(m, t, curve, dropout=float(d)))
        histories[d] = bundle.history
        _print_run(m, t, curve)
        tracker.log(
            ds, f"{opt_label} dropout={d:g}", m,
            hypothesis=f"Attention/FFN dropout improves {opt_label} Transformer val RMSE",
            decision="",
            notes=(f"lr={lr}  best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )
        del bundle, m
        gc.collect()
        torch.cuda.empty_cache()
    table = pd.DataFrame(rows)
    _finish_table(
        table, ds, f"{opt_label} dropout sweep",
        ["val_RMSE", "dropout"], lambda r: f"dropout={r['dropout']:g}",
        [(f"dropout={d:g}", histories[d]) for d in dropouts],
        art, f"tfm_{opt_label.lower()}_dropout", f"{ds}: {opt_label} dropout  n_layers={n_layers}",
    )


def hp_wd_sweep(
    train_df, val_df, feature_cols, *, ds, method, tracker, art, weight_decays,
    random_state, device, n_layers=None, d_model=None, window_size=None,
    lr=None, warmup_epochs=None, grad_clip=None, batch_size=None,
    grad_accum=None, dropout=None, optimizer=None, momentum=None, log_every=20,
):
    opt_label = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD"}.get(
        str(optimizer).lower(), "AdamW"
    ) if optimizer else "AdamW"
    print(f"{ds}  n_layers={n_layers}  lr={lr}  batch_size={batch_size}")
    print(f"weight_decay grid: {tuple(weight_decays)}")
    rows, histories = [], {}
    for wd in weight_decays:
        print(f"\n=== {ds}  {opt_label}  weight_decay={wd:g} ===")
        fit_kw = _fit_kw(
            n_layers=n_layers, d_model=d_model, window_size=window_size,
            lr=lr, warmup_epochs=warmup_epochs, grad_clip=grad_clip,
            batch_size=batch_size, grad_accum=grad_accum, dropout=dropout, optimizer=optimizer,
            momentum=momentum, weight_decay=float(wd),
        )
        bundle, m, t = fit_eval(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            **fit_kw,
        )
        curve = best_epoch_from_history(bundle.history)
        rows.append(_row_from(m, t, curve, weight_decay=float(wd)))
        histories[wd] = bundle.history
        _print_run(m, t, curve)
        tracker.log(
            ds, f"{opt_label} weight_decay={wd:g}", m,
            hypothesis=f"With architecture and LR locked, weight decay improves {opt_label} val RMSE",
            decision="",
            notes=(f"lr={lr}  batch_size={batch_size}  "
                   f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )
        del bundle, m
        gc.collect()
        torch.cuda.empty_cache()
    table = pd.DataFrame(rows)
    _finish_table(
        table, ds, f"{opt_label} weight-decay sweep",
        ["val_RMSE", "weight_decay"],
        lambda r: f"weight_decay={r['weight_decay']:g}",
        [(f"wd={wd:g}", histories[wd]) for wd in weight_decays],
        art, f"tfm_{opt_label.lower()}_wd", f"{ds}: {opt_label} weight decay  n_layers={n_layers}",
    )


def hp_momentum_sweep(
    train_df, val_df, feature_cols, *, ds, method, tracker, art, momentum_grid,
    random_state, device, n_layers=None, d_model=None, window_size=None,
    lr=None, warmup_epochs=None, grad_clip=None, batch_size=None,
    grad_accum=None, dropout=None, weight_decay=None, optimizer="sgd",
    log_every=20,
):
    """SGD momentum sweep. Only meaningful for optimizer='sgd' — Adam/AdamW
    ignore momentum entirely, so running this with either is a no-op."""
    from IPython.display import display

    opt_label = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD"}.get(
        str(optimizer).lower(), "SGD"
    ) if optimizer else "SGD"
    print(f"{ds}  n_layers={n_layers}  lr={lr}  batch_size={batch_size}")
    print(f"momentum grid: {tuple(momentum_grid)}")
    rows, histories = [], {}
    for mom in momentum_grid:
        mom = float(mom)
        print(f"\n=== {ds}  {opt_label}  momentum={mom:g} ===")
        fit_kw = _fit_kw(
            n_layers=n_layers, d_model=d_model, window_size=window_size,
            lr=lr, warmup_epochs=warmup_epochs, grad_clip=grad_clip,
            batch_size=batch_size, grad_accum=grad_accum, dropout=dropout,
            weight_decay=weight_decay, optimizer=optimizer, momentum=mom,
        )
        bundle, m, t = fit_eval(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            **fit_kw,
        )
        curve = best_epoch_from_history(bundle.history)
        rows.append(_row_from(m, t, curve, momentum=mom))
        histories[mom] = bundle.history
        _print_run(m, t, curve)
        tracker.log(
            ds, f"{opt_label} momentum={mom:g}", m,
            hypothesis=f"A different {opt_label} momentum improves val RMSE",
            decision="",
            notes=(f"lr={lr}  best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )
        del bundle, m
        gc.collect()
        torch.cuda.empty_cache()
    table = pd.DataFrame(rows)
    _finish_table(
        table, ds, f"{opt_label} momentum sweep",
        ["val_RMSE", "momentum"], lambda r: f"momentum={r['momentum']:g}",
        [(f"momentum={mom:g}", histories[mom]) for mom in momentum_grid],
        art, f"tfm_{opt_label.lower()}_momentum",
        f"{ds}: {opt_label} momentum  n_layers={n_layers}",
    )


def hp_lr_wd_grid(
    train_df, val_df, feature_cols, *, ds, method, tracker, art, lrs,
    weight_decays, random_state, device, n_layers=None, d_model=None,
    window_size=None, warmup_epochs=None, grad_clip=None, batch_size=None,
    grad_accum=None, dropout=None, log_every=20, optimizer=None, momentum=None,
    best=None,
):
    from IPython.display import display

    opt_label = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD"}.get(
        str(optimizer).lower(), "AdamW"
    ) if optimizer else "AdamW"
    print(f"{ds}  {opt_label}  n_layers={n_layers}  d_model={d_model}  "
          f"window_size={window_size}  batch_size={batch_size}")
    print(f"lr grid: {tuple(lrs)}")
    print(f"weight_decay grid: {tuple(weight_decays)}")
    rows, histories = [], {}
    for lr in lrs:
        for wd in weight_decays:
            print(f"\n=== {ds}  {opt_label} grid  lr={lr:g}  weight_decay={wd:g} ===")
            fit_kw = _fit_kw(
                n_layers=n_layers, d_model=d_model, window_size=window_size,
                lr=float(lr), warmup_epochs=warmup_epochs, grad_clip=grad_clip,
                batch_size=batch_size, grad_accum=grad_accum, dropout=dropout,
                weight_decay=float(wd), optimizer=optimizer, momentum=momentum,
            )
            bundle, m, t = fit_eval(
                train_df, val_df, feature_cols, method=method,
                random_state=random_state, device=device, log_every=log_every,
                **fit_kw,
            )
            curve = best_epoch_from_history(bundle.history)
            rows.append(_row_from(
                m, t, curve, lr=float(lr), weight_decay=float(wd),
            ))
            histories[(lr, wd)] = bundle.history
            _print_run(m, t, curve)
            tracker.log(
                ds, f"{opt_label} grid lr={lr:g} wd={wd:g}", m,
                hypothesis=f"Joint {opt_label} lr and weight decay improves val RMSE",
                decision="",
                notes=(f"n_layers={n_layers}  batch_size={batch_size}  "
                       f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                       f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
                train_time_s=t,
            )
            del bundle, m
            gc.collect()
            torch.cuda.empty_cache()
    table = pd.DataFrame(rows)
    print(f"\n{ds} — {opt_label} grid search (lower val_RMSE is better)")
    display(table)
    if table.empty:
        print("No finite grid combinations.")
        return
    bestep = table.sort_values(["best_val_RMSE", "lr", "weight_decay"]).iloc[0]
    print(f"Lowest best-epoch val RMSE: lr={bestep['lr']:g}  "
          f"weight_decay={bestep['weight_decay']:g}  "
          f"best_val_RMSE={bestep['best_val_RMSE']:.4f} "
          f"@ epoch {int(bestep['best_epoch'])}")
    rec = {
        "n_layers": n_layers,
        "d_model": d_model,
        "window_size": window_size,
        "lr": float(bestep["lr"]),
        "warmup_epochs": warmup_epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "weight_decay": float(bestep["weight_decay"]),
        "dropout": dropout,
        "grad_clip": grad_clip,
        "momentum": momentum,
        "best_epoch": int(bestep["best_epoch"]),
        "best_val_RMSE": float(bestep["best_val_RMSE"]),
    }
    if best is not None:
        best.setdefault(ds, {})[opt_label] = rec

    _save_val_plot(
        art, f"tfm_{opt_label.lower()}_grid", ds,
        f"{ds}: {opt_label} grid  n_layers={n_layers}",
        [(f"lr={lr:g} wd={wd:g}", h) for (lr, wd), h in histories.items()],
    )


def show_optim_best(optim_best):
    from IPython.display import display

    ds_order = ("FD001", "FD002", "FD003", "FD004")
    rows = []
    for ds in ds_order:
        ds_recs = optim_best.get(ds) or {}

        for label, rec in ds_recs.items():
            rows.append({
                "dataset": ds,
                "optimizer": label,
                "n_layers": rec.get("n_layers", ""),
                "d_model": rec.get("d_model", ""),
                "window_size": rec.get("window_size", ""),
                "lr": f"{rec['lr']:g}",
                "warmup_epochs": rec.get("warmup_epochs", ""),
                "batch_size": rec.get("batch_size", ""),
                "grad_accum": rec.get("grad_accum", ""),
                "weight_decay": f"{rec['weight_decay']:g}",
                "dropout": rec.get("dropout", ""),
                "grad_clip": rec.get("grad_clip", ""),
                "momentum": rec.get("momentum", ""),
                "best_epoch": rec["best_epoch"],
                "best_val_RMSE": rec["best_val_RMSE"],
            })

    display(pd.DataFrame(rows))


def _optim_label(optimizer):
    s = str(optimizer)
    if s in ("Adam", "AdamW", "SGD"):
        return s
    return {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD"}[s.lower()]


def _optim_name(optimizer):
    s = str(optimizer)
    if s in ("Adam", "AdamW", "SGD"):
        return {"Adam": "adam", "AdamW": "adamw", "SGD": "sgd"}[s]
    return s.lower()


def _torch_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


_TFM_FIT_KEYS = (
    "n_layers", "d_model", "nhead", "window_size", "lr", "warmup_epochs",
    "batch_size", "grad_accum", "weight_decay", "dropout", "grad_clip",
    "dim_feedforward", "epochs", "momentum",
)


def save_from_optim_best(
    *,
    optim_best,
    ds,
    optimizer,
    feature_cols,
    method,
    data_dir,
    art,
    random_state,
    device,
    clip_value=125,
    n_regimes=None,
    log_every=20,
    early_stopping=True,
    patience=None,
    min_delta=0.0,
):
    """Retrain the chosen ``optim_best`` row and save the best-val weights.

    ``early_stopping=True`` (default) keeps the best-validation epoch's
    weights. ``patience=None`` runs every epoch and only checkpoints; set an
    int to also stop early.
    """
    from pathlib import Path
    from utils.preprocessing import labelled_splits, RegimeStandardizer
    from utils import constants as C

    if ds is ... or optimizer is ... or feature_cols is ... or method is ...:
        raise ValueError("fill ds, optimizer, feats, and SCALE_METHOD, then re-run")
    
    label = _optim_label(optimizer)
    rec = dict(optim_best[ds][label])
    
    _, _, _, trd, vad, te = labelled_splits(ds, data_dir, clip_value=clip_value)
    feats = list(feature_cols)
    regime_std = None
    if n_regimes:
        sensor_feats = [c for c in C.SENSOR_COLS if c in feats]
        regime_std = RegimeStandardizer(
            n_regimes=int(n_regimes), seed=random_state,
        ).fit(trd, sensor_feats)
        trd = regime_std.transform(trd)
        vad = regime_std.transform(vad)
        te = regime_std.transform(te)
        feats = sensor_feats

    fit_kw = {k: rec[k] for k in _TFM_FIT_KEYS if k in rec}
    if isinstance(fit_kw.get("d_model"), list):
        fit_kw["d_model"] = tuple(fit_kw["d_model"])   # JSON list -> tuple
    fit_kw["optimizer"] = _optim_name(optimizer)   # always explicit: default here is adamw
    bundle, m, t = fit_eval(
        trd, vad, feats, method=method,
        random_state=random_state, device=device, log_every=log_every,
        early_stopping=early_stopping, patience=patience, min_delta=min_delta,
        **fit_kw,
    )
    path = Path(art) / "models" / f"tfm_{ds}_{label}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": bundle.model.state_dict(),
        "rec": rec,
        "feature_cols": feats,
        "scale_method": method,
        "ds": ds,
        "optimizer": label,
        "scaler": bundle.scaler,
        "n_regimes": n_regimes,
        "regime_std": regime_std,
        "clip_value": clip_value,
        "best_epoch": bundle.best_epoch,
        "best_val_RMSE": bundle.best_val_rmse,
        "early_stopping": bool(early_stopping),
        "patience": patience,
    }, path)
    print("saved", path.resolve())
    if bundle.best_epoch is not None:
        print(f"best epoch={bundle.best_epoch}  "
              f"(ran {bundle.stopped_epoch} epochs)")
    print(ev.format_metrics(m))
    print(f"train_time_s={t:.2f}")
    return path, bundle, te


def load_model(path, device=None):
    from pathlib import Path

    if path is ...:
        raise ValueError("fill path from the Save cell, then re-run")
    if device is None:
        device = get_device()
    path = Path(path)
    ckpt = _torch_load(path, device)
    rec = ckpt["rec"]
    feats = list(ckpt["feature_cols"])
    raw_d_model = rec.get("d_model")
    if isinstance(raw_d_model, (tuple, list)):
        d_model = tuple(int(d) for d in raw_d_model)
        last_dim = d_model[-1]
    else:
        d_model = int(raw_d_model or BASELINE_TRANSFORMER["d_model"])
        last_dim = d_model
    model = RULTransformer(
        n_features=len(feats),
        d_model=d_model,
        nhead=int(rec.get("nhead") or BASELINE_TRANSFORMER["nhead"]),
        n_layers=int(rec.get("n_layers") or BASELINE_TRANSFORMER["n_layers"]),
        dim_feedforward=int(rec.get("dim_feedforward") or (2 * last_dim)),
        dropout=float(rec.get("dropout") or 0.0),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    bundle = FittedTransformer(
        model, device, pd.DataFrame(), scaler=ckpt.get("scaler"),
        best_epoch=ckpt.get("best_epoch"),
        best_val_rmse=ckpt.get("best_val_RMSE"),
    )
    print("loaded", path.resolve())
    return bundle, ckpt


def run_official_test(bundle, test_df, feature_cols, window_size, target="RUL"):
    """Official last-window test RMSE and NASA score (same clip as training)."""
    te = test_df.copy()
    feats = list(feature_cols)
    if bundle.scaler is not None:
        te[feats] = bundle.scaler.transform(te[feats])
    X, y = last_window_xy(te, feats, window_size, target)
    pred = bundle.predict(X)
    rmse = ev.rmse(y, pred)
    nasa = ev.nasa_score(y, pred)
    print(f"TEST last-window RMSE={rmse:.4f}")
    print(f"TEST last-window NASA={nasa:.4f}")
    return rmse
