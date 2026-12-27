"""
Reusable helpers for LSTM RUL experiments on C-MAPSS.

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
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from utils import evaluation as ev
from utils.dataset import create_dataloader
from utils.preprocessing import scale_features
from utils.seed import set_seed
from utils.windowing import window_xy, last_window_xy

# Untuned baseline. Window 30 is the usual C-MAPSS LSTM length.
# 1-layer LSTM(32) → Linear(1), Adam, MSE. Full 100 epochs, no early stopping.
BASELINE_LSTM = {
    "window_size": 30,
    "hidden_size": 32,
    "num_layers": 1,
    "dropout": 0.0,
    "epochs": 100,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 0.0,
    "optimizer": "adam",
    "loss": "mse",
    "initialization": "xavier_orthogonal",
    "forget_bias": 1.0,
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
    info = dict(BASELINE_LSTM)
    info["device"] = str(device)
    info["torch"] = torch.__version__
    info["cuda_available"] = bool(torch.cuda.is_available())
    if device.type == "cuda":
        info["cuda_device"] = torch.cuda.get_device_name(device)
    else:
        info["cuda_device"] = None
    return info


class RULLSTM(nn.Module):
    """LSTM over a sliding window, last timestep → linear RUL.

    ``hidden_dims`` is a per-layer size tuple. Equal sizes use one stacked
    ``nn.LSTM``. Mixed sizes stack one-layer LSTMs. If omitted, ``hidden_size``
    and ``num_layers`` are used (baseline). ``bidirectional=False`` is the
    baseline; True concatenates forward and reverse last-step states.
    """

    def __init__(
        self, n_features, hidden_size=32, num_layers=1, dropout=0.0,
        hidden_dims=None, bidirectional=False,
    ):
        super().__init__()
        if hidden_dims is not None:
            dims = tuple(int(h) for h in hidden_dims)
        else:
            dims = (int(hidden_size),) * int(num_layers)
        if len(dims) < 1:
            raise ValueError("need at least one LSTM layer")
        n_layers = len(dims)
        drop = float(dropout) if n_layers > 1 else 0.0
        self.bidirectional = bool(bidirectional)
        out_scale = 2 if self.bidirectional else 1
        self.lstm = None
        self.lstms = None
        self.inter_drop = None
        if len(set(dims)) == 1:
            self.lstm = nn.LSTM(
                input_size=int(n_features),
                hidden_size=dims[0],
                num_layers=n_layers,
                batch_first=True,
                dropout=drop,
                bidirectional=self.bidirectional,
            )
            self.fc = nn.Linear(dims[0] * out_scale, 1)
        else:
            cells = []
            in_sz = int(n_features)
            for h in dims:
                cells.append(nn.LSTM(
                    input_size=in_sz,
                    hidden_size=h,
                    num_layers=1,
                    batch_first=True,
                    bidirectional=self.bidirectional,
                ))
                in_sz = h * out_scale
            self.lstms = nn.ModuleList(cells)
            if drop > 0:
                self.inter_drop = nn.Dropout(drop)
            self.fc = nn.Linear(dims[-1] * out_scale, 1)
        init_xavier_orthogonal(self)

    def forward(self, x):
        if self.lstm is not None:
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])
        out = x
        last = len(self.lstms) - 1
        for i, cell in enumerate(self.lstms):
            out, _ = cell(out)
            if i < last and self.inter_drop is not None:
                out = self.inter_drop(out)
        return self.fc(out[:, -1, :])


def init_xavier_orthogonal(model: nn.Module) -> None:
    """Xavier on input and output weights, orthogonal on recurrent, forget bias 1."""
    for name, param in model.named_parameters():
        if "weight_ih" in name:
            nn.init.xavier_uniform_(param)
        elif "weight_hh" in name:
            nn.init.orthogonal_(param)
        elif name.endswith("fc.weight"):
            nn.init.xavier_uniform_(param)
        elif "bias" in name:
            nn.init.zeros_(param)
            if "lstm" in name:
                n = param.size(0)
                param.data[n // 4: n // 2].fill_(1.0)


class FittedLSTM:
    """Predict-wrapper so ``utils.evaluation.evaluate_split`` works on windows."""

    def __init__(self, model, device, history: pd.DataFrame, scaler=None):
        self.model = model
        self.device = device
        self.history = history
        self.scaler = scaler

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


# @torch.no_grad()
# def predict_numpy(model, X, device) -> np.ndarray:
#     model.eval()
#     t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(device)
#     return model(t).squeeze(-1).detach().cpu().numpy()

@torch.no_grad()
def predict_numpy(model, X, device, batch_size=256) -> np.ndarray:
    model.eval()
    X = np.asarray(X, dtype=np.float32)
    outs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i+batch_size]).to(device)
        outs.append(model(xb).squeeze(-1).detach().cpu().numpy())
    return np.concatenate(outs)


def best_epoch_from_history(history: pd.DataFrame) -> dict:
    if history is None or len(history) == 0:
        raise ValueError("empty epoch history")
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
    ax.set_title(f"{name}: LSTM RMSE by epoch" if name else "LSTM RMSE by epoch")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


def _filled_or_default(name, value, default, cast):
    if value is ...:
        raise ValueError(
            f"fill {name} from the previous sweep, then re-run this cell"
        )
    if value is None:
        return cast(default)
    return cast(value)


def _make_optimizer(name, parameters, lr, weight_decay, momentum=0.0):
    if name == "adam":
        return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(
            parameters, lr=lr, weight_decay=weight_decay, momentum=float(momentum)
        )
    raise ValueError(f"unsupported optimizer {name!r}; expected 'adam', 'adamw', or 'sgd'")


def fit_eval(
    train_df,
    val_df,
    feature_cols,
    target="RUL",
    method=None,
    random_state=42,
    device=None,
    window_size=None,
    hidden_size=None,
    num_layers=None,
    hidden_dims=None,
    dropout=None,
    epochs=None,
    early_stopping=False,
    patience=None,
    batch_size=None,
    lr=None,
    weight_decay=None,
    optimizer=None,
    momentum=None,
    grad_clip=None,
    bidirectional=None,
    log_every=0,
):
    """
    Scale (train-fit), window, fit the baseline LSTM, score train + val.

    Full ``epochs`` budget — **no early stopping**.
    ``optimizer`` is ``"adam"`` (default), ``"adamw"``, or ``"sgd"``.
    ``grad_clip`` is max grad-norm; omitted / ``None`` means no clipping.
    ``bidirectional`` defaults to False (unidirectional baseline).
    """
    if device is None:
        device = get_device()
    window_size = _filled_or_default("window_size", window_size, BASELINE_LSTM["window_size"], int)
    hidden_size = _filled_or_default("hidden_size", hidden_size, BASELINE_LSTM["hidden_size"], int)
    num_layers = _filled_or_default("num_layers", num_layers, BASELINE_LSTM["num_layers"], int)
    dropout = _filled_or_default("dropout", dropout, BASELINE_LSTM["dropout"], float)
    epochs = _filled_or_default("epochs", epochs, BASELINE_LSTM["epochs"], int)
    batch_size = _filled_or_default("batch_size", batch_size, BASELINE_LSTM["batch_size"], int)
    lr = _filled_or_default("lr", lr, BASELINE_LSTM["lr"], float)
    weight_decay = _filled_or_default(
        "weight_decay", weight_decay, BASELINE_LSTM["weight_decay"], float,
    )
    if optimizer is ...:
        raise ValueError("fill optimizer from the previous sweep")
    optimizer = str(
        BASELINE_LSTM["optimizer"] if optimizer is None else optimizer
    ).lower()
    if momentum is ...:
        raise ValueError("fill momentum from the previous sweep")
    momentum = 0.0 if momentum is None else float(momentum)
    if grad_clip is ...:
        raise ValueError("fill grad_clip from the previous sweep")
    if hidden_dims is ... or hidden_dims == ():
        raise ValueError("fill hidden_dims from architecture, then re-run this cell")
    bidirectional = _filled_or_default(
        "bidirectional", bidirectional, False, bool,
    )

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

    model_kw = dict(
        n_features=len(feature_cols),
        dropout=dropout,
        bidirectional=bidirectional,
    )
    if hidden_dims is not None:
        model_kw["hidden_dims"] = tuple(int(h) for h in hidden_dims)
    else:
        model_kw["hidden_size"] = hidden_size
        model_kw["num_layers"] = num_layers
    model = RULLSTM(**model_kw).to(device)
    opt = _make_optimizer(optimizer, model.parameters(), lr, weight_decay, momentum)
    loss_fn = nn.MSELoss()
    non_blocking = device.type == "cuda"

    hist_rows = []
    t0 = time.perf_counter()
    diverged = False

    best_val_rmse = float("inf")     # NEW
    best_state = None                # NEW
    patience_counter = 0             # NEW

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=non_blocking)
            yb = yb.to(device, non_blocking=non_blocking)
            opt.zero_grad(set_to_none=True)
            pred = model(xb).squeeze(-1)
            loss = loss_fn(pred, yb)
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            if grad_clip is not None and float(grad_clip) > 0:
                nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            opt.step()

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

        if early_stopping:                                  # NEW block, only runs if requested
            if np.isfinite(va_rmse) and va_rmse < best_val_rmse:
                best_val_rmse = va_rmse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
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

        if early_stopping and patience is not None and patience_counter >= patience:
            print(f"  early stop at epoch {epoch} (no improvement for {patience} epochs)")
            break

    if early_stopping and best_state is not None:
        model.load_state_dict(best_state)

    train_time = time.perf_counter() - t0
    history = pd.DataFrame(hist_rows)
    bundle = FittedLSTM(model, device, history, scaler=scaler)
    last = hist_rows[-1] if hist_rows else None
    n_features = int(len(feature_cols))
    if last is None or not (
        np.isfinite(last["train_RMSE"]) and np.isfinite(last["val_RMSE"])
    ):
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
    """True if ``rmse_after`` is not meaningfully worse than ``rmse_before``."""
    return ev.prefer_simpler(rmse_before, rmse_after, tol_frac=tol_frac)


def investigate_flagged_features(
    train_df,
    val_df,
    feature_cols,
    candidates,
    tol_frac=0.002,
    target="RUL",
    method=None,
    random_state=42,
    device=None,
    verbose=True,
):
    """Drop EDA-flagged columns one at a time under a 0.2% val-RMSE parsimony rule."""
    return ev.investigate_flagged_features(
        train_df, val_df, feature_cols, candidates,
        fit_fn=fit_eval, tol_frac=tol_frac, target=target, verbose=verbose,
        method=method, random_state=random_state, device=device,
    )


def forward_validation(
    train_df,
    val_df,
    kept_features,
    removed_features,
    target="RUL",
    tol_frac=0.002,
    method=None,
    random_state=42,
    device=None,
    verbose=True,
):
    """Try adding each removed feature back; keep only if val RMSE improves > 0.2%."""
    return ev.forward_validation(
        train_df, val_df, kept_features, removed_features,
        fit_fn=fit_eval, target=target, tol_frac=tol_frac, verbose=verbose,
        method=method, random_state=random_state, device=device,
    )


def scaling_sweep(
    train_df,
    val_df,
    feature_cols,
    methods=None,
    target="RUL",
    random_state=42,
    device=None,
):
    """Compare scalers with an otherwise-identical baseline LSTM."""
    return ev.scaling_sweep(
        train_df, val_df, feature_cols,
        fit_fn=fit_eval, methods=methods, target=target,
        prefer_method="standard", random_state=random_state, device=device,
    )


def compare_clip_rul(
    trd_raw,
    vad_raw,
    trd,
    vad,
    feature_cols,
    *,
    ds,
    tracker,
    random_state,
    device,
):
    """Raw RUL vs RUL clipped at 125."""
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
                decision=f"Accept (target for further {ds} LSTM work)")
    return m_raw, m_clip


def run_scaling_sweep(
    train_df,
    val_df,
    feature_cols,
    *,
    ds,
    tracker,
    methods,
    random_state,
    device,
):
    """Scaling sweep plus the E3 tracker row."""
    from IPython.display import display

    scale_report, scale_method = scaling_sweep(
        train_df, val_df, feature_cols,
        methods=methods,
        random_state=random_state, device=device,
    )
    display(scale_report)
    print(f"Locked scaling method: {scale_method!r}")

    best_row = scale_report.loc[scale_report["method"] == scale_method].iloc[0]
    tracker.log(
        ds, "E3 scaling sweep",
        {"train_RMSE": best_row["train_RMSE"], "val_RMSE": best_row["val_RMSE"],
         "val_MAE": best_row["val_MAE"], "val_R2": best_row["val_R2"],
         "n_features": int(best_row["n_features"])},
        hypothesis="LSTM typically needs feature scaling; sweep all shared scalers",
        decision=f"Lock method={scale_method!r}",
    )
    return scale_report, scale_method


def drop_readd_flagged(
    train_df,
    val_df,
    feature_cols,
    candidates,
    *,
    method,
    ds,
    tracker,
    random_state,
    device,
):
    """Drop flagged columns within 0.2% val RMSE, then try add-back."""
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
    train_df,
    val_df,
    feature_cols,
    *,
    method,
    ds,
    tracker,
    art,
    random_state,
    device,
    log_every=20,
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
    fig.savefig(art / "plots" / f"lstm_baseline_eval_curve_{ds}.png", dpi=110)
    plt.show()

    tr_s, va_s, _ = scale_features(
        train_df, val_df, method=method, feature_cols=list(feature_cols),
    )
    X_va, y_va = window_xy(
        va_s, feature_cols, BASELINE_LSTM["window_size"],
    )
    pred = bundle.predict(X_va)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ev.plot_pred_vs_actual(y_va, pred, name=f"{ds} LSTM baseline", ax=ax[0])
    ev.plot_residuals(y_va, pred, name=f"{ds} LSTM baseline", ax=ax[1])
    plt.tight_layout()
    plt.show()

    tracker.log(
        ds, "E5 LSTM baseline", m_base,
        hypothesis="Xavier/orthogonal LSTM with forget bias 1 is the untuned baseline",
        decision="",
        notes=(f"best_val_RMSE={curve['best_val_RMSE']:.4f} @ epoch "
               f"{curve['best_epoch']}/{curve['n_epochs']}"),
        train_time_s=t_base,
    )
    display(tracker.summary(ds))


def arch_depth_sweep(
    train_df,
    val_df,
    feature_cols,
    *,
    ds,
    method,
    tracker,
    art,
    layers,
    random_state,
    device,
    log_every=20,
):
    """Depth sweep. ``layers`` is assigned in the notebook cell."""
    import matplotlib.pyplot as plt
    from IPython.display import display

    rows, histories = [], {}

    for n_layers in layers:
        print(f"\n=== {ds}  LSTM layers={n_layers} ===")
        bundle_d, m_d, t_d = fit_eval(
            train_df, val_df, feature_cols, method=method,
            num_layers=n_layers,
            random_state=random_state, device=device, log_every=log_every,
        )
        curve_d = best_epoch_from_history(bundle_d.history)
        n_params = sum(p.numel() for p in bundle_d.model.parameters())
        rows.append({
            "layers": int(n_layers),
            "n_params": int(n_params),
            "train_RMSE": float(m_d["train_RMSE"]),
            "val_RMSE": float(m_d["val_RMSE"]),
            "best_epoch": int(curve_d["best_epoch"]),
            "best_val_RMSE": float(curve_d["best_val_RMSE"]),
            "val_RMSE_rise_after_best": float(curve_d["val_RMSE_rise_after_best"]),
            "train_time_s": float(t_d),
        })
        histories[n_layers] = bundle_d.history
        print(ev.format_metrics(m_d))
        print(f"n_params={n_params}  train_time_s={t_d:.2f}")
        print(f"best val RMSE={curve_d['best_val_RMSE']:.4f} at epoch {curve_d['best_epoch']}")
        print(f"final val RMSE={curve_d['final_val_RMSE']:.4f}  "
              f"rise after best={curve_d['val_RMSE_rise_after_best']:+.4f}")
        tracker.log(
            ds, f"HP LSTM layers={n_layers}", m_d,
            hypothesis="Holding hidden size at 32, extra LSTM layers improve val RMSE",
            decision="",
            notes=(f"best_val_RMSE={curve_d['best_val_RMSE']:.4f} @ epoch "
                   f"{curve_d['best_epoch']}/{curve_d['n_epochs']}"),
            train_time_s=t_d,
        )

        del bundle_d, m_d, t_d
        gc.collect()
        torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    lo, hi = min(layers), max(layers)
    print(f"\n{ds} — LSTM layers {lo}–{hi} (lower val_RMSE is better)")
    display(table)

    best100 = table.sort_values(["val_RMSE", "n_params"]).iloc[0]
    bestep = table.sort_values(["best_val_RMSE", "n_params"]).iloc[0]
    print(f"Lowest epoch-100 val RMSE: layers={int(best100['layers'])}  "
          f"val_RMSE={best100['val_RMSE']:.4f}")
    print(f"Lowest best-epoch val RMSE: layers={int(bestep['layers'])}  "
          f"best_val_RMSE={bestep['best_val_RMSE']:.4f} "
          f"@ epoch {int(bestep['best_epoch'])}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n_layers, hist in histories.items():
        ax.plot(hist["epoch"], hist["val_RMSE"], label=f"layers={n_layers}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("val RMSE")
    ax.set_title(f"{ds}: LSTM layers {lo}–{hi}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(art / "plots" / f"lstm_arch_depth_{ds}.png", dpi=110)
    plt.show()


def arch_width_sweep(
    train_df,
    val_df,
    feature_cols,
    *,
    ds,
    method,
    tracker,
    art,
    widths,
    random_state,
    device,
    log_every=20,
):
    """Width sweep. Layer count is ``len`` of each ``hidden_dims`` tuple."""
    import matplotlib.pyplot as plt
    from IPython.display import display

    rows, histories = [], {}

    for hidden in widths:
        n_layers = len(tuple(hidden))
        print(f"\n=== {ds}  {n_layers}-layer  hidden_dims={hidden} ===")
        bundle_w, m_w, t_w = fit_eval(
            train_df, val_df, feature_cols, method=method,
            hidden_dims=hidden,
            random_state=random_state, device=device, log_every=log_every,
        )
        curve_w = best_epoch_from_history(bundle_w.history)
        n_params = sum(p.numel() for p in bundle_w.model.parameters())
        rows.append({
            "layers": int(n_layers),
            "hidden_dims": str(hidden),
            "n_params": int(n_params),
            "train_RMSE": float(m_w["train_RMSE"]),
            "val_RMSE": float(m_w["val_RMSE"]),
            "best_epoch": int(curve_w["best_epoch"]),
            "best_val_RMSE": float(curve_w["best_val_RMSE"]),
            "val_RMSE_rise_after_best": float(curve_w["val_RMSE_rise_after_best"]),
            "train_time_s": float(t_w),
        })
        histories[str(hidden)] = bundle_w.history
        print(ev.format_metrics(m_w))
        print(f"n_params={n_params}  train_time_s={t_w:.2f}")
        print(f"best val RMSE={curve_w['best_val_RMSE']:.4f} at epoch {curve_w['best_epoch']}")
        print(f"final val RMSE={curve_w['final_val_RMSE']:.4f}  "
              f"rise after best={curve_w['val_RMSE_rise_after_best']:+.4f}")
        tracker.log(
            ds, f"HP LSTM width {hidden}", m_w,
            hypothesis=(f"With {n_layers} LSTM layers, a different hidden size "
                       "improves val RMSE"),
            decision="",
            notes=(f"best_val_RMSE={curve_w['best_val_RMSE']:.4f} @ epoch "
                   f"{curve_w['best_epoch']}/{curve_w['n_epochs']}"),
            train_time_s=t_w,
        )

        del bundle_w, m_w, t_w
        gc.collect()
        torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    layer_ns = {len(tuple(h)) for h in widths}
    if len(layer_ns) == 1:
        kind = f"{next(iter(layer_ns))}-layer hidden-size sweep"
    else:
        kind = "hidden-size sweep"
    print(f"\n{ds} — {kind} (lower val_RMSE is better)")
    display(table)

    best100 = table.sort_values(["val_RMSE", "n_params"]).iloc[0]
    bestep = table.sort_values(["best_val_RMSE", "n_params"]).iloc[0]
    print(f"Lowest epoch-100 val RMSE: {best100['hidden_dims']}  "
          f"val_RMSE={best100['val_RMSE']:.4f}")
    print(f"Lowest best-epoch val RMSE: {bestep['hidden_dims']}  "
          f"best_val_RMSE={bestep['best_val_RMSE']:.4f} "
          f"@ epoch {int(bestep['best_epoch'])}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for hidden in widths:
        hist = histories[str(hidden)]
        ax.plot(hist["epoch"], hist["val_RMSE"], label=str(hidden))
    ax.set_xlabel("epoch")
    ax.set_ylabel("val RMSE")
    ax.set_title(f"{ds}: LSTM {kind}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(art / "plots" / f"lstm_arch_width_{ds}.png", dpi=110)
    plt.show()


def compare_regime_std(
    train_df,
    val_df,
    feature_cols,
    sensor_cols,
    *,
    ds,
    tracker,
    random_state,
    device,
    n_regimes=6,
):
    """With vs without regime-wise sensor standardisation."""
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


def _opt_label(optimizer):
    return {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD"}[str(optimizer).lower()]


def _fit_kw(
    hidden_dims=None,
    window_size=None,
    lr=None,
    batch_size=None,
    weight_decay=None,
    dropout=None,
    grad_clip=None,
    optimizer=None,
    momentum=None,
    bidirectional=None,
):
    kw = {}
    if hidden_dims is not None:
        kw["hidden_dims"] = hidden_dims
    if window_size is not None:
        kw["window_size"] = window_size
    if lr is not None:
        kw["lr"] = lr
    if batch_size is not None:
        kw["batch_size"] = batch_size
    if weight_decay is not None:
        kw["weight_decay"] = weight_decay
    if dropout is not None:
        kw["dropout"] = dropout
    if grad_clip is not None or grad_clip is ...:
        kw["grad_clip"] = grad_clip
    if optimizer is not None and optimizer != "adam":
        kw["optimizer"] = optimizer
    if momentum is not None:
        kw["momentum"] = momentum
    if bidirectional is not None or bidirectional is ...:
        kw["bidirectional"] = bidirectional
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


def window_sweep(
    train_df,
    val_df,
    feature_cols,
    *,
    ds,
    method,
    tracker,
    art,
    windows,
    hidden_dims,
    random_state,
    device,
    log_every=20,
):
    """Window-length sweep. ``windows`` and ``hidden_dims`` are assigned in the cell."""
    from IPython.display import display

    rows, histories = [], {}
    for w in windows:
        print(f"\n=== {ds}  window_size={w}  hidden_dims={hidden_dims} ===")
        bundle, m, t = fit_eval(
            train_df, val_df, feature_cols, method=method,
            hidden_dims=hidden_dims, window_size=int(w),
            random_state=random_state, device=device, log_every=log_every,
        )
        curve = best_epoch_from_history(bundle.history)
        rows.append(_row_from(m, t, curve, window_size=int(w)))
        histories[int(w)] = bundle.history
        _print_run(m, t, curve)
        tracker.log(
            ds, f"HP LSTM window={w}", m,
            hypothesis="A different window length improves val RMSE",
            decision="",
            notes=(f"hidden_dims={hidden_dims}  best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )

        del bundle, m, t
        gc.collect()
        torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    _finish_table(
        table, ds, "window-size sweep",
        ["val_RMSE", "window_size"],
        lambda r: f"window_size={int(r['window_size'])}",
        [(f"window={w}", histories[int(w)]) for w in windows],
        art, "lstm_window", f"{ds}: LSTM window size  hidden={hidden_dims}",
    )


def hp_bidirectional_sweep(
    train_df,
    val_df,
    feature_cols,
    *,
    ds,
    method,
    tracker,
    art,
    directions,
    hidden_dims,
    window_size,
    random_state,
    device,
    log_every=20,
):
    """Unidirectional vs bidirectional. ``directions`` is assigned in the cell."""
    print(f"{ds}  hidden_dims={hidden_dims}  window_size={window_size}")
    print(f"bidirectional grid: {tuple(directions)}")

    rows, histories = [], {}
    for flag in directions:
        flag = bool(flag)
        print(f"\n=== {ds}  bidirectional={flag} ===")
        fit_kw = _fit_kw(
            hidden_dims=hidden_dims, window_size=window_size,
            bidirectional=flag,
        )
        bundle, m, t = fit_eval(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            **fit_kw,
        )
        curve = best_epoch_from_history(bundle.history)
        n_params = sum(p.numel() for p in bundle.model.parameters())
        rows.append(_row_from(
            m, t, curve, bidirectional=flag, n_params=int(n_params),
        ))
        histories[flag] = bundle.history
        _print_run(m, t, curve, n_params=n_params)
        tracker.log(
            ds, f"HP LSTM bidirectional={flag}", m,
            hypothesis="A bidirectional LSTM improves val RMSE vs unidirectional",
            decision="",
            notes=(f"hidden_dims={hidden_dims}  window_size={window_size}  "
                   f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )

        del bundle, m, t
        gc.collect()
        torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    _finish_table(
        table, ds, "bidirectional sweep",
        ["val_RMSE", "n_params"],
        lambda r: f"bidirectional={r['bidirectional']}",
        [(f"bidirectional={k}", histories[bool(k)]) for k in directions],
        art, "lstm_bidirectional",
        f"{ds}: LSTM bidirectional  hidden={hidden_dims}",
    )


def hp_lr_sweep(
    train_df,
    val_df,
    feature_cols,
    *,
    ds,
    method,
    tracker,
    art,
    lr_grid,
    random_state,
    device,
    optimizer="adam",
    refined=False,
    hidden_dims=None,
    window_size=None,
    grad_clip=None,
    dropout=None,
    batch_size=None,
    weight_decay=None,
    momentum=None,
    bidirectional=None,
    log_every=20,
):
    """Learning-rate sweep. Grid is assigned in the notebook cell."""
    label = _opt_label(optimizer)
    skip_nan = str(optimizer).lower() == "sgd"
    tag = f"{label} refined" if refined else label
    print(f"{ds}  {label}  hidden_dims={hidden_dims}  window_size={window_size}  "
          f"bidirectional={bidirectional}")
    print(f"{label} lr grid: {list(lr_grid)}")

    rows, histories = [], {}
    for lr in lr_grid:
        print(f"\n=== {ds}  {tag}  lr={lr:g} ===")
        fit_kw = _fit_kw(
            hidden_dims=hidden_dims, window_size=window_size, lr=float(lr),
            batch_size=batch_size, weight_decay=weight_decay, dropout=dropout,
            grad_clip=grad_clip, optimizer=optimizer, momentum=momentum,
            bidirectional=bidirectional,
        )
        got = _try_fit(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            fit_kw=fit_kw, skip_nan=skip_nan, skip_label=f"lr={lr:g}",
        )
        if got is None:
            continue
        bundle, m, t = got
        curve = best_epoch_from_history(bundle.history)
        rows.append(_row_from(m, t, curve, lr=float(lr)))
        histories[lr] = bundle.history
        _print_run(m, t, curve)
        hyp = (
            f"A finer {label} learning rate around the coarse winner improves val RMSE"
            if refined else
            f"A different {label} learning rate improves val RMSE"
        )
        tracker.log(
            ds, f"{tag} lr={lr:g}", m, hypothesis=hyp, decision="",
            notes=(f"hidden_dims={hidden_dims}  window_size={window_size}  "
                   f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )

        del bundle, m, t
        gc.collect()
        torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    opt = str(optimizer).lower()
    stem = f"lstm_{opt}_lr_refine" if refined else f"lstm_{opt}_lr"
    kind = f"{label} refined learning-rate sweep" if refined else f"{label} learning-rate sweep"
    _finish_table(
        table, ds, kind, ["val_RMSE", "lr"],
        lambda r: f"lr={r['lr']:g}",
        [(f"lr={lr:g}", histories[lr]) for lr in lr_grid if lr in histories],
        art, stem, f"{ds}: {kind}  hidden={hidden_dims}",
    )


def hp_clip_sweep(
    train_df,
    val_df,
    feature_cols,
    *,
    ds,
    method,
    tracker,
    art,
    clip_grid,
    random_state,
    device,
    hidden_dims=None,
    window_size=None,
    lr=None,
    optimizer="adam",
    bidirectional=None,
    log_every=20,
):
    """Grad-clip sweep. ``clip_grid`` is assigned in the notebook cell. ``None`` = off."""
    from IPython.display import display

    label = _opt_label(optimizer)
    skip_nan = str(optimizer).lower() == "sgd"
    print(f"{ds}  {label}  hidden_dims={hidden_dims}  window_size={window_size}  "
          f"bidirectional={bidirectional}  lr={lr}")
    print(f"grad_clip grid: {tuple(clip_grid)}")

    rows, histories = [], {}
    for clip in clip_grid:
        show = "off" if clip is None else f"{clip:g}"
        print(f"\n=== {ds}  {label}  grad_clip={show} ===")
        fit_kw = _fit_kw(
            hidden_dims=hidden_dims, window_size=window_size, lr=lr,
            grad_clip=clip, optimizer=optimizer, bidirectional=bidirectional,
        )
        got = _try_fit(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            fit_kw=fit_kw, skip_nan=skip_nan, skip_label=f"grad_clip={show}",
        )
        if got is None:
            continue
        bundle, m, t = got
        curve = best_epoch_from_history(bundle.history)
        rows.append(_row_from(
            m, t, curve,
            grad_clip=("off" if clip is None else float(clip)),
        ))
        histories[show] = bundle.history
        _print_run(m, t, curve)
        tracker.log(
            ds, f"{label} grad_clip={show}", m,
            hypothesis="Gradient clipping stabilizes LSTM training and improves val RMSE",
            decision="",
            notes=(f"hidden_dims={hidden_dims}  lr={lr}  "
                   f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )

        del bundle, m, t
        gc.collect()
        torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    print(f"\n{ds} — {label} grad-clip sweep (lower val_RMSE is better)")
    display(table)
    if table.empty:
        print("No finite runs in this grid.")
        return
    bestep = table.sort_values(["best_val_RMSE"]).iloc[0]
    print(f"Lowest best-epoch val RMSE: grad_clip={bestep['grad_clip']}  "
          f"best_val_RMSE={bestep['best_val_RMSE']:.4f} "
          f"@ epoch {int(bestep['best_epoch'])}")
    opt = str(optimizer).lower()
    _save_val_plot(
        art, f"lstm_{opt}_clip", ds,
        f"{ds}: {label} grad clip  hidden={hidden_dims}",
        [(f"clip={k}", h) for k, h in histories.items()],
    )


def hp_batch_sweep(
    train_df,
    val_df,
    feature_cols,
    *,
    ds,
    method,
    tracker,
    art,
    batch_sizes,
    random_state,
    device,
    optimizer="adam",
    hidden_dims=None,
    window_size=None,
    lr=None,
    grad_clip=None,
    dropout=None,
    weight_decay=None,
    momentum=None,
    bidirectional=None,
    log_every=20,
):
    """Batch-size sweep. Grid is assigned in the notebook cell."""
    label = _opt_label(optimizer)
    skip_nan = str(optimizer).lower() == "sgd"
    print(f"{ds}  {label}  hidden_dims={hidden_dims}  window_size={window_size}  "
          f"bidirectional={bidirectional}  lr={lr}")
    print(f"batch sizes: {tuple(batch_sizes)}")

    rows, histories = [], {}
    for bs in batch_sizes:
        print(f"\n=== {ds}  {label}  batch_size={bs} ===")
        fit_kw = _fit_kw(
            hidden_dims=hidden_dims, window_size=window_size, lr=lr,
            batch_size=int(bs), weight_decay=weight_decay, dropout=dropout,
            grad_clip=grad_clip, optimizer=optimizer, momentum=momentum,
            bidirectional=bidirectional,
        )
        got = _try_fit(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            fit_kw=fit_kw, skip_nan=skip_nan, skip_label=f"batch_size={bs}",
        )
        if got is None:
            continue
        bundle, m, t = got
        curve = best_epoch_from_history(bundle.history)
        rows.append(_row_from(m, t, curve, batch_size=int(bs)))
        histories[int(bs)] = bundle.history
        _print_run(m, t, curve)
        tracker.log(
            ds, f"{label} batch_size={bs}", m,
            hypothesis="With LR locked, a different batch size improves val RMSE",
            decision="",
            notes=(f"hidden_dims={hidden_dims}  lr={lr}  "
                   f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )

        del bundle, m, t
        gc.collect()
        torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    opt = str(optimizer).lower()
    _finish_table(
        table, ds, f"{label} batch-size sweep",
        ["val_RMSE", "batch_size"],
        lambda r: f"batch_size={int(r['batch_size'])}",
        [(f"batch={bs}", histories[int(bs)]) for bs in batch_sizes if int(bs) in histories],
        art, f"lstm_{str(optimizer).lower()}_batch",
        f"{ds}: {label} batch size  hidden={hidden_dims}",
    )


def hp_wd_sweep(
    train_df,
    val_df,
    feature_cols,
    *,
    ds,
    method,
    tracker,
    art,
    weight_decays,
    random_state,
    device,
    optimizer="adam",
    hidden_dims=None,
    window_size=None,
    lr=None,
    batch_size=None,
    grad_clip=None,
    dropout=None,
    momentum=None,
    bidirectional=None,
    log_every=20,
):
    """Weight-decay sweep. Grid is assigned in the notebook cell."""
    label = _opt_label(optimizer)
    skip_nan = str(optimizer).lower() == "sgd"
    print(f"{ds}  {label}  hidden_dims={hidden_dims}  lr={lr}  batch_size={batch_size}")
    print(f"weight_decay grid: {tuple(weight_decays)}")

    rows, histories = [], {}
    for wd in weight_decays:
        print(f"\n=== {ds}  {label}  weight_decay={wd:g} ===")
        fit_kw = _fit_kw(
            hidden_dims=hidden_dims, window_size=window_size, lr=lr,
            batch_size=batch_size, weight_decay=float(wd), dropout=dropout,
            grad_clip=grad_clip, optimizer=optimizer, momentum=momentum,
            bidirectional=bidirectional,
        )
        got = _try_fit(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            fit_kw=fit_kw, skip_nan=skip_nan, skip_label=f"weight_decay={wd:g}",
        )
        if got is None:
            continue
        bundle, m, t = got
        curve = best_epoch_from_history(bundle.history)
        rows.append(_row_from(m, t, curve, weight_decay=float(wd)))
        histories[wd] = bundle.history
        _print_run(m, t, curve)
        tracker.log(
            ds, f"{label} weight_decay={wd:g}", m,
            hypothesis="With architecture, LR, and batch size locked, weight decay improves val RMSE",
            decision="",
            notes=(f"hidden_dims={hidden_dims}  lr={lr}  batch_size={batch_size}  "
                   f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )

        del bundle, m, t
        gc.collect()
        torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    _finish_table(
        table, ds, f"{label} weight-decay sweep",
        ["val_RMSE", "weight_decay"],
        lambda r: f"weight_decay={r['weight_decay']:g}",
        [(f"wd={wd:g}", histories[wd]) for wd in weight_decays if wd in histories],
        art, f"lstm_{str(optimizer).lower()}_wd",
        f"{ds}: {label} weight decay  hidden={hidden_dims}",
    )


def hp_dropout_sweep(
    train_df,
    val_df,
    feature_cols,
    *,
    ds,
    method,
    tracker,
    art,
    dropouts,
    random_state,
    device,
    optimizer="adam",
    hidden_dims=None,
    window_size=None,
    lr=None,
    batch_size=None,
    weight_decay=None,
    grad_clip=None,
    momentum=None,
    bidirectional=None,
    log_every=20,
):
    """Dropout sweep. Grid is assigned in the notebook cell."""
    label = _opt_label(optimizer)
    print(f"{ds}  {label}  hidden_dims={hidden_dims}  lr={lr}  batch_size={batch_size}")
    print(f"dropout grid: {tuple(dropouts)}")

    rows, histories = [], {}
    for d in dropouts:
        print(f"\n=== {ds}  {label}  dropout={d:g} ===")
        fit_kw = _fit_kw(
            hidden_dims=hidden_dims, window_size=window_size, lr=lr,
            batch_size=batch_size, weight_decay=weight_decay, dropout=float(d),
            grad_clip=grad_clip, optimizer=optimizer, momentum=momentum,
            bidirectional=bidirectional,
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
            ds, f"{label} dropout={d:g}", m,
            hypothesis="With 2+ LSTM layers, dropout between layers improves val RMSE",
            decision="",
            notes=(f"hidden_dims={hidden_dims}  lr={lr}  "
                   f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )

        del bundle, m, t
        gc.collect()
        torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    _finish_table(
        table, ds, f"{label} dropout sweep",
        ["val_RMSE", "dropout"],
        lambda r: f"dropout={r['dropout']:g}",
        [(f"dropout={d:g}", histories[d]) for d in dropouts],
        art, f"lstm_{str(optimizer).lower()}_dropout",
        f"{ds}: {label} dropout  hidden={hidden_dims}",
    )


def hp_momentum_sweep(
    train_df,
    val_df,
    feature_cols,
    *,
    ds,
    method,
    tracker,
    art,
    momentums,
    random_state,
    device,
    hidden_dims=None,
    window_size=None,
    lr=None,
    batch_size=None,
    weight_decay=None,
    dropout=None,
    grad_clip=None,
    bidirectional=None,
    log_every=20,
):
    """SGD momentum sweep. Grid is assigned in the notebook cell."""
    print(f"{ds}  SGD  hidden_dims={hidden_dims}  lr={lr}  batch_size={batch_size}")
    print(f"momentum grid: {tuple(momentums)}")

    rows, histories = [], {}
    for mom in momentums:
        print(f"\n=== {ds}  SGD  momentum={mom:g} ===")
        fit_kw = _fit_kw(
            hidden_dims=hidden_dims, window_size=window_size, lr=lr,
            batch_size=batch_size, weight_decay=weight_decay, dropout=dropout,
            grad_clip=grad_clip, optimizer="sgd", momentum=float(mom),
            bidirectional=bidirectional,
        )
        got = _try_fit(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            fit_kw=fit_kw, skip_nan=True, skip_label=f"momentum={mom:g}",
        )
        if got is None:
            continue
        bundle, m, t = got
        curve = best_epoch_from_history(bundle.history)
        rows.append(_row_from(m, t, curve, momentum=float(mom)))
        histories[mom] = bundle.history
        _print_run(m, t, curve)
        tracker.log(
            ds, f"SGD momentum={mom:g}", m,
            hypothesis="With SGD LR, batch, and weight decay locked, momentum improves val RMSE",
            decision="",
            notes=(f"hidden_dims={hidden_dims}  lr={lr}  "
                   f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )

        del bundle, m, t
        gc.collect()
        torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    _finish_table(
        table, ds, "SGD momentum sweep",
        ["val_RMSE", "momentum"],
        lambda r: f"momentum={r['momentum']:g}",
        [(f"mom={mom:g}", histories[mom]) for mom in momentums if mom in histories],
        art, "lstm_sgd_momentum",
        f"{ds}: SGD momentum  hidden={hidden_dims}",
    )


def hp_lr_wd_grid(
    train_df,
    val_df,
    feature_cols,
    *,
    ds,
    method,
    tracker,
    art,
    lrs,
    weight_decays,
    random_state,
    device,
    optimizer="adam",
    hidden_dims=None,
    window_size=None,
    batch_size=None,
    dropout=None,
    grad_clip=None,
    momentum=None,
    bidirectional=None,
    log_every=20,
    best=None,
):
    """LR × weight-decay grid. Grids are assigned in the notebook cell."""
    from IPython.display import display

    label = _opt_label(optimizer)
    skip_nan = str(optimizer).lower() == "sgd"
    print(f"{ds}  {label}  hidden_dims={hidden_dims}  window_size={window_size}  "
          f"batch_size={batch_size}")
    print(f"lr grid: {tuple(lrs)}")
    print(f"weight_decay grid: {tuple(weight_decays)}")

    rows, histories = [], {}
    for lr in lrs:
        for wd in weight_decays:
            print(f"\n=== {ds}  {label} grid  lr={lr:g}  weight_decay={wd:g} ===")
            fit_kw = _fit_kw(
                hidden_dims=hidden_dims, window_size=window_size, lr=float(lr),
                batch_size=batch_size, weight_decay=float(wd), dropout=dropout,
                grad_clip=grad_clip, optimizer=optimizer, momentum=momentum,
                bidirectional=bidirectional,
            )
            got = _try_fit(
                train_df, val_df, feature_cols, method=method,
                random_state=random_state, device=device, log_every=log_every,
                fit_kw=fit_kw, skip_nan=skip_nan,
                skip_label=f"lr={lr:g} wd={wd:g}",
            )
            if got is None:
                continue
            bundle, m, t = got
            curve = best_epoch_from_history(bundle.history)
            rows.append(_row_from(m, t, curve, lr=float(lr), weight_decay=float(wd)))
            histories[(lr, wd)] = bundle.history
            _print_run(m, t, curve)
            tracker.log(
                ds, f"{label} grid lr={lr:g} wd={wd:g}", m,
                hypothesis=f"Joint {label} lr and weight decay improves val RMSE",
                decision="",
                notes=(f"hidden_dims={hidden_dims}  batch_size={batch_size}  "
                       f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                       f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
                train_time_s=t,
            )

            del bundle, m, t
            gc.collect()
            torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    print(f"\n{ds} — {label} grid search (lower val_RMSE is better)")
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
        "hidden_dims": hidden_dims,
        "window_size": window_size,
        "bidirectional": bidirectional,
        "lr": float(bestep["lr"]),
        "batch_size": batch_size,
        "weight_decay": float(bestep["weight_decay"]),
        "dropout": dropout,
        "grad_clip": grad_clip,
        "best_epoch": int(bestep["best_epoch"]),
        "best_val_RMSE": float(bestep["best_val_RMSE"]),
    }
    if str(optimizer).lower() == "sgd":
        rec["momentum"] = momentum
    if best is not None:
        best.setdefault(ds, {})[label] = rec

    series = [
        (f"lr={lr:g} wd={wd:g}", hist) for (lr, wd), hist in histories.items()
    ]
    _save_val_plot(
        art, f"lstm_{str(optimizer).lower()}_grid", ds,
        f"{ds}: {label} grid  hidden={hidden_dims}",
        series,
    )


def show_optim_best(optim_best):
    from IPython.display import display

    ds_order = ("FD001", "FD002", "FD003", "FD004")
    opt_order = ("Adam", "AdamW", "SGD")
    rows = []
    for ds in ds_order:
        opts = optim_best.get(ds, {})
        for opt in opt_order:
            rec = opts.get(opt)
            if rec is None:
                continue
            row = {
                "dataset": ds,
                "optimizer": opt,
                "hidden_dims": rec["hidden_dims"],
                "window_size": rec.get("window_size", ""),
                "bidirectional": rec.get("bidirectional", ""),
                "lr": f"{rec['lr']:g}",
                "batch_size": rec["batch_size"],
                "weight_decay": f"{rec['weight_decay']:g}",
                "dropout": rec.get("dropout", ""),
                "grad_clip": rec.get("grad_clip", ""),
                "momentum": rec.get("momentum", ""),
                "best_epoch": rec["best_epoch"],
                "best_val_RMSE": rec["best_val_RMSE"],
            }
            rows.append(row)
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


_LSTM_FIT_KEYS = (
    "hidden_dims", "window_size", "lr", "batch_size", "weight_decay",
    "dropout", "grad_clip", "bidirectional", "momentum", "epochs",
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
):
    """Retrain the chosen ``optim_best`` row and save weights."""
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

    fit_kw = {k: rec[k] for k in _LSTM_FIT_KEYS if k in rec}
    opt_name = _optim_name(optimizer)
    if opt_name != "adam":
        fit_kw["optimizer"] = opt_name
    if fit_kw.get("hidden_dims") is not None:
        fit_kw["hidden_dims"] = tuple(fit_kw["hidden_dims"])
    bundle, m, t = fit_eval(
        trd, vad, feats, method=method,
        random_state=random_state, device=device, log_every=log_every,
        **fit_kw,
    )
    path = Path(art) / "models" / f"lstm_{ds}_{label}.pt"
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
    }, path)
    print("saved", path.resolve())
    print(ev.format_metrics(m))
    print(f"train_time_s={t:.2f}")
    return path, bundle, te


def load_model(path, device=None):
    """Load a bundle saved by ``save_from_optim_best``."""
    from pathlib import Path

    if path is ...:
        raise ValueError("fill path from the Save cell, then re-run")
    if device is None:
        device = get_device()
    path = Path(path)
    ckpt = _torch_load(path, device)
    rec = ckpt["rec"]
    feats = list(ckpt["feature_cols"])
    hidden = rec.get("hidden_dims")
    model_kw = dict(
        n_features=len(feats),
        dropout=float(rec.get("dropout") or 0.0),
        bidirectional=bool(rec.get("bidirectional") or False),
    )
    if hidden is not None:
        model_kw["hidden_dims"] = tuple(hidden)
    model = RULLSTM(**model_kw).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    bundle = FittedLSTM(model, device, pd.DataFrame(), scaler=ckpt.get("scaler"))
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