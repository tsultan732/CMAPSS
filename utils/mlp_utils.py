"""
Reusable helpers for MLP RUL experiments on C-MAPSS.

Model-specific only. Shared prep lives elsewhere:
* ``utils.preprocessing`` — RUL / clip / ``get_scaler`` / ``RegimeStandardizer``
* ``utils.dataset`` — engine-grouped train/val split
* ``utils.evaluation`` — metrics + ``ExperimentTracker`` + shared
  parsimony / scaling helpers
* ``utils.constants`` — EDA column decisions
* ``utils.seed`` — CPU/GPU RNG

Do **not** import from ``linear_models_utils``, ``random_forest_utils``,
or ``xgboost_utils``.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from utils import evaluation as ev
from utils.preprocessing import get_scaler
from utils.seed import set_seed

# Explicit baseline — not tuned. Architecture/training knobs stay here so the
# notebook can print the exact constructor. Analogous to XGBoost's 100 rounds:
# 100 epochs, no early stopping; per-epoch RMSE is recorded only.
#
# Hidden Linear layers (those followed by ReLU) use He/Kaiming normal
# (He et al. 2015): fan_in, nonlinearity="relu", biases zero.
# The output Linear has no ReLU and is left at the PyTorch default.
BASELINE_MLP = {
    "hidden_dims": (64, 32),
    "activation": "relu",
    "dropout": 0.0,
    "epochs": 100,
    "batch_size": 256,
    "lr": 1e-3,
    "weight_decay": 0.0,
    "optimizer": "adam",
    "loss": "mse",
    "hidden_weight_init": "kaiming_normal",
    "hidden_weight_init_mode": "fan_in",
    "hidden_weight_init_nonlinearity": "relu",
    "hidden_bias_init": "zeros",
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
    info = dict(BASELINE_MLP)
    info["device"] = str(device)
    info["torch"] = torch.__version__
    info["cuda_available"] = bool(torch.cuda.is_available())
    if device.type == "cuda":
        info["cuda_device"] = torch.cuda.get_device_name(device)
    else:
        info["cuda_device"] = None
    return info


def init_he_hidden_linear(linear: nn.Linear) -> None:
    """He/Kaiming normal on a ReLU hidden ``Linear``; bias ← 0."""
    nn.init.kaiming_normal_(
        linear.weight,
        mode=BASELINE_MLP["hidden_weight_init_mode"],
        nonlinearity=BASELINE_MLP["hidden_weight_init_nonlinearity"],
    )
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


class RULMLP(nn.Module):
    """Fully-connected regressor: Linear-ReLU blocks, linear output.

    Each hidden ``Linear`` (the layer immediately before ``ReLU``) is
    initialised with He/Kaiming normal (``fan_in``, ``nonlinearity="relu"``)
    and zero bias. The final ``Linear`` (no ReLU) keeps the PyTorch default.
    """

    def __init__(self, in_dim, hidden_dims=(64, 32), dropout=0.0, activation="relu"):
        super().__init__()
        if activation != "relu":
            raise ValueError(f"Baseline activation is ReLU; got {activation!r}.")
        layers: list[nn.Module] = []
        d = int(in_dim)
        for h in hidden_dims:
            hidden = nn.Linear(d, int(h))
            init_he_hidden_linear(hidden)
            layers.append(hidden)
            layers.append(nn.ReLU())
            if dropout and dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            d = int(h)
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class FittedMLP:
    """
    Thin predict-wrapper so ``utils.evaluation.evaluate_split`` works.

    Holds the torch module, optional sklearn scaler (train-fit only), device,
    and per-epoch RMSE history.
    """

    def __init__(
        self,
        model,
        scaler,
        device,
        history: pd.DataFrame,
        best_epoch=None,
        best_val_rmse=None,
    ):
        self.model = model
        self.scaler = scaler
        self.device = device
        self.history = history
        self.best_epoch = best_epoch
        self.best_val_rmse = best_val_rmse

    def predict(self, X):
        return predict_numpy(self.model, X, self.device, scaler=self.scaler)


def make_xy(df, feature_cols, target="RUL"):
    """Return (X DataFrame, y ndarray) for the given feature columns."""
    return ev.make_xy(df, feature_cols, target=target, dtype=np.float32)


def _to_numpy(X) -> np.ndarray:
    if hasattr(X, "to_numpy"):
        return np.asarray(X.to_numpy(), dtype=np.float32)
    return np.asarray(X, dtype=np.float32)


def _make_loader(X, y, batch_size, shuffle, seed, pin_memory):
    xt = torch.from_numpy(np.asarray(X, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(y, dtype=np.float32).reshape(-1))
    ds = TensorDataset(xt, yt)
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    return DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=shuffle,
        generator=generator,
        pin_memory=pin_memory,
        num_workers=0,
    )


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
def predict_numpy(model, X, device, scaler=None) -> np.ndarray:
    """Numpy predictions from a fitted ``RULMLP`` (optional scaler)."""
    model.eval()
    arr = _to_numpy(X)
    if scaler is not None:
        arr = np.asarray(scaler.transform(arr), dtype=np.float32)
    t = torch.from_numpy(arr).to(device)
    return model(t).squeeze(-1).detach().cpu().numpy()


def best_epoch_from_history(history: pd.DataFrame) -> dict:
    """Epoch (1-based) at which validation RMSE was lowest, plus end-of-run."""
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
    """Train vs validation RMSE across epochs."""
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
    ax.set_title(f"{name}: MLP RMSE by epoch" if name else "MLP RMSE by epoch")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


def _make_optimizer(name, parameters, lr, weight_decay, momentum=0.0):
    """Adam, AdamW, or SGD. ``momentum`` is used only for SGD (PyTorch default 0)."""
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
    hidden_dims=None,
    dropout=None,
    epochs=None,
    batch_size=None,
    lr=None,
    weight_decay=None,
    optimizer=None,
    momentum=None,
    log_every=0,
    early_stopping=False,
    patience=100,
):
    """
    Fit the baseline MLP (optional scaler) and score train + validation.

    Scaler is fit on train only. By default, training uses early stopping
    with ``patience`` epochs and restores the best validation weights.
    Per-epoch RMSE is stored on ``bundle.history``.

    ``optimizer`` is ``"adam"`` (default), ``"adamw"``, or ``"sgd"``.
    Existing notebook cells that omit it keep Adam. ``momentum`` is used
    only for SGD; omitted cells keep 0.

    Returns
    -------
    bundle : FittedMLP
    metrics : dict
    train_time_s : float
    """
    if device is None:
        device = get_device()
    hidden_dims = tuple(BASELINE_MLP["hidden_dims"] if hidden_dims is None else hidden_dims)
    dropout = float(BASELINE_MLP["dropout"] if dropout is None else dropout)
    epochs = int(BASELINE_MLP["epochs"] if epochs is None else epochs)
    batch_size = int(BASELINE_MLP["batch_size"] if batch_size is None else batch_size)
    lr = float(BASELINE_MLP["lr"] if lr is None else lr)
    weight_decay = float(BASELINE_MLP["weight_decay"] if weight_decay is None else weight_decay)
    optimizer = str(BASELINE_MLP["optimizer"] if optimizer is None else optimizer).lower()
    momentum = 0.0 if momentum is None else float(momentum)

    set_seed(random_state)
    X_tr, y_tr = make_xy(train_df, feature_cols, target)
    X_va, y_va = make_xy(val_df, feature_cols, target)

    scaler = get_scaler(method)
    X_tr_np = _to_numpy(X_tr)
    X_va_np = _to_numpy(X_va)
    if scaler is not None:
        X_tr_np = np.asarray(scaler.fit_transform(X_tr_np), dtype=np.float32)
        X_va_np = np.asarray(scaler.transform(X_va_np), dtype=np.float32)

    pin = device.type == "cuda"
    train_loader = _make_loader(
        X_tr_np, y_tr, batch_size, shuffle=True, seed=random_state, pin_memory=pin
    )
    # Full-split loaders for the epoch curve (no shuffle).
    tr_eval = _make_loader(
        X_tr_np, y_tr, batch_size, shuffle=False, seed=random_state, pin_memory=pin
    )
    va_eval = _make_loader(
        X_va_np, y_va, batch_size, shuffle=False, seed=random_state, pin_memory=pin
    )

    model = RULMLP(
        in_dim=X_tr_np.shape[1],
        hidden_dims=hidden_dims,
        dropout=dropout,
        activation=BASELINE_MLP["activation"],
    ).to(device)
    opt = _make_optimizer(
        optimizer, model.parameters(), lr, weight_decay, momentum=momentum
    )
    loss_fn = nn.MSELoss()
    non_blocking = device.type == "cuda"

    hist_rows = []
    t0 = time.perf_counter()
    diverged = False

    # Keep the actual best validation weights in memory. This is important
    # because the caller may request early stopping and the saved model must
    # correspond to the best validation epoch, not the final epoch.
    best_val_rmse = float("inf")
    best_epoch = None
    best_state_dict = None
    epochs_without_improvement = 0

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

        if log_every and epoch % int(log_every) == 0:
            print(f"  epoch {epoch:3d}/{epochs}  train_RMSE={tr_rmse:.4f}  "
                  f"val_RMSE={va_rmse:.4f}")

        if not (np.isfinite(tr_rmse) and np.isfinite(va_rmse)):
            diverged = True
            if not (log_every and epoch % int(log_every) == 0):
                print(f"  epoch {epoch:3d}/{epochs}  train_RMSE=nan  "
                      f"val_RMSE=nan  (diverged)")
            break

        # Strict improvement: the first finite epoch is always a candidate.
        if va_rmse < best_val_rmse:
            best_val_rmse = float(va_rmse)
            best_epoch = int(epoch)
            best_state_dict = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if early_stopping and epochs_without_improvement >= int(patience):
            print(
                f"  early stopping at epoch {epoch}/{epochs}  "
                f"best_val_RMSE={best_val_rmse:.4f} @ epoch {best_epoch}"
            )
            break

    train_time = time.perf_counter() - t0
    history = pd.DataFrame(hist_rows)

    # Restore the best validation weights before evaluating/returning.
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        model.to(device)

    bundle = FittedMLP(
        model,
        scaler,
        device,
        history,
        best_epoch=best_epoch,
        best_val_rmse=(
            float(best_val_rmse) if np.isfinite(best_val_rmse) else None
        ),
    )
    last = hist_rows[-1] if hist_rows else None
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
            "n_features": int(len(feature_cols)),
        }
    else:
        try:
            metrics = ev.evaluate_split(
                bundle, X_tr, y_tr, X_va, y_va, n_features=len(feature_cols)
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
                "n_features": int(len(feature_cols)),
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
    **mlp_kwargs,
):
    """
    Drop EDA-flagged columns one at a time under a parsimony rule.

    Drop if val RMSE stays within ``tol_frac`` of the current working RMSE;
    otherwise keep. Sequential — each decision updates the working set.
    """
    return ev.investigate_flagged_features(
        train_df, val_df, feature_cols, candidates,
        fit_fn=fit_eval, tol_frac=tol_frac, target=target, verbose=verbose,
        method=method, random_state=random_state, device=device, **mlp_kwargs,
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
    **mlp_kwargs,
):
    """
    Try adding each removed feature back; keep only if val RMSE improves
    by more than ``tol_frac`` relative (same rule as RF / XGB / LR).
    """
    return ev.forward_validation(
        train_df, val_df, kept_features, removed_features,
        fit_fn=fit_eval, target=target, tol_frac=tol_frac, verbose=verbose,
        method=method, random_state=random_state, device=device, **mlp_kwargs,
    )


def scaling_sweep(
    train_df,
    val_df,
    feature_cols,
    methods=None,
    target="RUL",
    random_state=42,
    device=None,
    **mlp_kwargs,
):
    """
    Compare scaling strategies with an otherwise-identical baseline MLP.

    ``methods`` defaults to all shared scalers plus no scaling.
    On an effective tie (within 0.2% of best val RMSE), prefer
    ``StandardScaler`` — MLPs are not scale-invariant (unlike trees).
    """
    return ev.scaling_sweep(
        train_df, val_df, feature_cols,
        fit_fn=fit_eval, methods=methods, target=target,
        prefer_method="standard", random_state=random_state,
        device=device, **mlp_kwargs,
    )


def arch_depth_sweep(
    train_df,
    val_df,
    feature_cols,
    *,
    ds,
    method,
    tracker,
    art,
    depths,
    random_state,
    device,
    log_every=20,
):
    """
    Depth sweep. ``depths`` is assigned in the notebook cell
    (layer count → hidden_dims). Same loop, prints, table, CSV, and plot.
    """
    import matplotlib.pyplot as plt
    from IPython.display import display

    rows, histories = [], {}

    for n_layers, hidden in depths.items():
        print(f"\n=== {ds}  layer {n_layers}  hidden_dims={hidden} ===")
        bundle_d, m_d, t_d = fit_eval(
            train_df, val_df, feature_cols, method=method,
            hidden_dims=hidden,
            random_state=random_state, device=device, log_every=log_every,
        )
        curve_d = best_epoch_from_history(bundle_d.history)
        n_params = sum(p.numel() for p in bundle_d.model.parameters())
        rows.append({
            "layer": n_layers,
            "hidden_dims": str(hidden),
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
            ds, f"HP depth {hidden}", m_d,
            hypothesis="Holding hidden width at 64, extra layers improve val RMSE",
            decision="",
            notes=(f"best_val_RMSE={curve_d['best_val_RMSE']:.4f} @ epoch "
                   f"{curve_d['best_epoch']}/{curve_d['n_epochs']}"),
            train_time_s=t_d,
        )

    table = pd.DataFrame(rows)
    lo, hi = min(depths), max(depths)
    print(f"\n{ds} — layers {lo}–{hi} (lower val_RMSE is better)")
    display(table)

    best100 = table.sort_values(["val_RMSE", "n_params"]).iloc[0]
    bestep = table.sort_values(["best_val_RMSE", "n_params"]).iloc[0]
    print(f"Lowest epoch-100 val RMSE: layer {int(best100['layer'])}  "
          f"{best100['hidden_dims']}  val_RMSE={best100['val_RMSE']:.4f}")
    print(f"Lowest best-epoch val RMSE: layer {int(bestep['layer'])}  "
          f"{bestep['hidden_dims']}  best_val_RMSE={bestep['best_val_RMSE']:.4f} "
          f"@ epoch {int(bestep['best_epoch'])}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n_layers, hist in histories.items():
        ax.plot(hist["epoch"], hist["val_RMSE"],
                label=f"layer {n_layers} {depths[n_layers]}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("val RMSE")
    ax.set_title(f"{ds}: layers {lo}–{hi}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(art / "plots" / f"mlp_arch_depth_w64_{ds}.png", dpi=110)
    plt.show()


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
    """Raw RUL vs RUL clipped at 125. Same prints and tracker rows as the notebook cells."""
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
                decision=f"Accept (target for further {ds} MLP work)")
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
    """Scaling sweep plus the notebook display and E3 tracker row."""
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
        hypothesis="MLP typically needs feature scaling; sweep all shared scalers",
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
    """Drop flagged columns within 0.2% val RMSE, then try add-back. Same as the E4 cells."""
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
    hidden_dims,
    random_state,
    device,
    log_every=20,
):
    """Untuned baseline fit, epoch curve, pred-vs-actual. Same as the E5 cells."""
    import matplotlib.pyplot as plt
    from IPython.display import display

    bundle, m_base, t_base = fit_eval(
        train_df, val_df, feature_cols, method=method,
        hidden_dims=hidden_dims,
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
    fig.savefig(art / "plots" / f"mlp_baseline_eval_curve_{ds}.png", dpi=110)
    plt.show()

    X_va, y_va = make_xy(val_df, feature_cols)
    pred = bundle.predict(X_va)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ev.plot_pred_vs_actual(y_va, pred, name=f"{ds} MLP baseline", ax=ax[0])
    ev.plot_residuals(y_va, pred, name=f"{ds} MLP baseline", ax=ax[1])
    plt.tight_layout()
    plt.show()

    tracker.log(
        ds, "E5 MLP baseline", m_base,
        hypothesis="He/ReLU RULMLP is the untuned baseline",
        decision="",
        notes=(f"best_val_RMSE={curve['best_val_RMSE']:.4f} @ epoch "
               f"{curve['best_epoch']}/{curve['n_epochs']}"),
        train_time_s=t_base,
    )
    display(tracker.summary(ds))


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
            ds, f"HP width {hidden}", m_w,
            hypothesis=(f"With {n_layers} hidden layers, a different width "
                       "improves val RMSE"),
            decision="",
            notes=(f"best_val_RMSE={curve_w['best_val_RMSE']:.4f} @ epoch "
                   f"{curve_w['best_epoch']}/{curve_w['n_epochs']}"),
            train_time_s=t_w,
        )

    table = pd.DataFrame(rows)
    layer_ns = {len(tuple(h)) for h in widths}
    if len(layer_ns) == 1:
        kind = f"{next(iter(layer_ns))}-layer width sweep"
    else:
        kind = "width sweep"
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
    ax.set_title(f"{ds}: {kind}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(art / "plots" / f"mlp_arch_width_{ds}.png", dpi=110)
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
    """With vs without regime-wise sensor standardisation. Same as the FD002/FD004 cells."""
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


def _fmt_lr(v):
    s = f"{float(v):.0e}"
    return s.replace("e-0", "e-").replace("e+0", "e+")


def _fmt_sci(v):
    x = float(v)
    if x == 0.0:
        return "0"
    t = f"{x:.0e}"
    return t.replace("e-0", "e-").replace("e+0", "e+")


def _opt_label(optimizer):
    return {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD"}[str(optimizer).lower()]


def _resolve_knobs(
    hidden_dims=None,
    lr=None,
    batch_size=None,
    weight_decay=None,
    momentum=None,
    optimizer=None,
):
    return {
        "hidden_dims": tuple(
            BASELINE_MLP["hidden_dims"] if hidden_dims is None else hidden_dims
        ),
        "lr": float(BASELINE_MLP["lr"] if lr is None else lr),
        "batch_size": int(BASELINE_MLP["batch_size"] if batch_size is None else batch_size),
        "weight_decay": float(
            BASELINE_MLP["weight_decay"] if weight_decay is None else weight_decay
        ),
        "momentum": 0.0 if momentum is None else float(momentum),
        "optimizer": str(
            BASELINE_MLP["optimizer"] if optimizer is None else optimizer
        ).lower(),
    }


def _fit_kw(knobs):
    kw = {
        "hidden_dims": knobs["hidden_dims"],
        "lr": knobs["lr"],
        "batch_size": knobs["batch_size"],
        "weight_decay": knobs["weight_decay"],
    }
    if knobs["optimizer"] != "adam":
        kw["optimizer"] = knobs["optimizer"]
    if knobs["optimizer"] == "sgd":
        kw["momentum"] = knobs["momentum"]
    return kw


def _try_fit(
    train_df, val_df, feature_cols, *, method, random_state, device, log_every,
    knobs, skip_nan, skip_label,
):
    try:
        bundle, m, t = fit_eval(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            **_fit_kw(knobs),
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


def _print_run(m, t, curve, n_params=None):
    print(ev.format_metrics(m))
    if n_params is None:
        print(f"train_time_s={t:.2f}")
    else:
        print(f"n_params={n_params}  train_time_s={t:.2f}")
    print(f"best val RMSE={curve['best_val_RMSE']:.4f} at epoch {curve['best_epoch']}")
    print(f"final val RMSE={curve['final_val_RMSE']:.4f}  "
          f"rise after best={curve['val_RMSE_rise_after_best']:+.4f}")


def _save_val_plot(art, stem, ds, xlabel, ylabel, title, series, legend_fontsize=None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, hist in series:
        ax.plot(hist["epoch"], hist["val_RMSE"], label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if legend_fontsize is None:
        ax.legend()
    else:
        ax.legend(fontsize=legend_fontsize)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(art / "plots" / f"{stem}_{ds}.png", dpi=110)
    plt.show()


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
    batch_size=None,
    weight_decay=None,
    log_every=20,
):
    """Learning-rate sweep. Grid is assigned in the notebook cell."""
    from IPython.display import display

    knobs = _resolve_knobs(
        hidden_dims=hidden_dims, batch_size=batch_size,
        weight_decay=weight_decay, optimizer=optimizer,
    )
    hidden = knobs["hidden_dims"]
    opt = knobs["optimizer"]
    label = _opt_label(opt)
    skip_nan = opt == "sgd"
    print_n_params = opt == "adam"
    sci = opt == "sgd" and refined

    if opt == "adam":
        print(f"{ds}  locked hidden_dims={hidden}")
        if refined:
            print(f"Adam refined lr grid: {list(lr_grid)}")
        else:
            print(f"Adam lr grid: {list(lr_grid)}")
    elif opt == "adamw":
        print(f"{ds}  AdamW  hidden_dims={hidden}  batch_size={knobs['batch_size']}  "
              f"weight_decay={knobs['weight_decay']}")
        print(f"AdamW lr grid: {list(lr_grid)}")
    else:
        print(f"{ds}  SGD  hidden_dims={hidden}")
        if sci:
            print("SGD lr grid:", [_fmt_lr(v) for v in lr_grid])
        else:
            print(f"SGD lr grid: {list(lr_grid)}")

    rows, histories = [], {}
    for lr in lr_grid:
        run = dict(knobs)
        run["lr"] = float(lr)
        if opt == "adam":
            tag = "Adam refined" if refined else "Adam"
            banner = f"{ds}  {tag}  lr={lr:g}  hidden_dims={hidden}"
            lr_show = f"{lr:g}"
        elif opt == "adamw":
            banner = f"{ds}  AdamW  lr={lr:g}"
            lr_show = f"{lr:g}"
        else:
            lr_show = _fmt_lr(lr) if sci else f"{lr:g}"
            banner = f"{ds}  SGD  lr={lr_show}"
        print(f"\n=== {banner} ===")
        got = _try_fit(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            knobs=run, skip_nan=skip_nan, skip_label=f"lr={lr_show}",
        )
        if got is None:
            continue
        bundle, m, t = got
        curve = best_epoch_from_history(bundle.history)
        n_params = sum(p.numel() for p in bundle.model.parameters())
        rows.append({
            "lr": float(lr),
            "train_RMSE": float(m["train_RMSE"]),
            "val_RMSE": float(m["val_RMSE"]),
            "best_epoch": int(curve["best_epoch"]),
            "best_val_RMSE": float(curve["best_val_RMSE"]),
            "val_RMSE_rise_after_best": float(curve["val_RMSE_rise_after_best"]),
            "train_time_s": float(t),
        })
        histories[lr] = bundle.history
        _print_run(m, t, curve, n_params=n_params if print_n_params else None)
        if opt == "adam":
            exp = f"Adam lr refine={lr:g}" if refined else f"Adam lr={lr:g}"
            hyp = (
                "A finer Adam learning rate around the coarse winner improves val RMSE"
                if refined else
                "A different Adam learning rate improves val RMSE"
            )
            notes = (f"hidden_dims={hidden}  best_val_RMSE={curve['best_val_RMSE']:.4f} "
                     f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}")
        elif opt == "adamw":
            exp = f"AdamW lr={lr:g}"
            hyp = "A different AdamW learning rate improves val RMSE"
            notes = (f"hidden_dims={hidden}  optimizer=adamw  "
                     f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                     f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}")
        else:
            exp = f"SGD lr={lr_show}"
            hyp = (
                "A refined SGD learning rate improves val RMSE" if refined else
                "A different SGD learning rate improves val RMSE"
            )
            notes = (f"hidden_dims={hidden}  optimizer=sgd  "
                     f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                     f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}")
        tracker.log(
            ds, exp, m, hypothesis=hyp, decision="", notes=notes, train_time_s=t,
        )

    table = pd.DataFrame(rows)
    kind = f"{label} refined learning-rate" if refined else f"{label} learning-rate"
    print(f"\n{ds} — {kind} sweep (lower val_RMSE is better)")

    show = table
    if opt == "sgd" and refined and not table.empty:
        show = table.copy()
        show["lr"] = table["lr"].map(_fmt_lr)
        display(show)
    else:
        display(table)

    if table.empty:
        print("No finite SGD LRs in this grid.")
    else:
        best100 = table.sort_values(["val_RMSE", "lr"]).iloc[0]
        bestep = table.sort_values(["best_val_RMSE", "lr"]).iloc[0]
        lr100 = _fmt_lr(best100["lr"]) if sci else f"{best100['lr']:g}"
        lrep = _fmt_lr(bestep["lr"]) if sci else f"{bestep['lr']:g}"
        print(f"Lowest epoch-100 val RMSE: lr={lr100}  "
              f"val_RMSE={best100['val_RMSE']:.4f}")
        print(f"Lowest best-epoch val RMSE: lr={lrep}  "
              f"best_val_RMSE={bestep['best_val_RMSE']:.4f} "
              f"@ epoch {int(bestep['best_epoch'])}")

    if opt == "adam":
        stem = "mlp_adam_lr_refine" if refined else "mlp_adam_lr"
        plot_title = (
            f"{ds}: Adam refined learning rate  hidden={hidden}" if refined else
            f"{ds}: Adam learning rate  hidden={hidden}"
        )
    elif opt == "adamw":
        stem = "mlp_adamw_lr"
        plot_title = f"{ds}: AdamW learning rate  hidden={hidden}"
    else:
        stem = "mlp_sgd_lr_refine" if refined else "mlp_sgd_lr"
        plot_title = (
            f"{ds}: SGD refined learning rate  hidden={hidden}" if refined else
            f"{ds}: SGD learning rate  hidden={hidden}"
        )

    series = []
    for lr in lr_grid:
        if lr not in histories:
            continue
        lab = f"lr={_fmt_lr(lr)}" if sci else f"lr={lr:g}"
        series.append((lab, histories[lr]))
    _save_val_plot(
        art, stem, ds, "epoch", "val RMSE", plot_title, series,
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
    lr=None,
    weight_decay=None,
    log_every=20,
):
    """Batch-size sweep. Grid is assigned in the notebook cell."""
    from IPython.display import display

    knobs = _resolve_knobs(
        hidden_dims=hidden_dims, lr=lr, weight_decay=weight_decay,
        optimizer=optimizer,
    )
    hidden = knobs["hidden_dims"]
    lr_locked = knobs["lr"]
    opt = knobs["optimizer"]
    label = _opt_label(opt)
    skip_nan = opt == "sgd"
    print_n_params = opt == "adam"
    sci = opt == "sgd"
    lr_show = _fmt_lr(lr_locked) if sci else f"{lr_locked}"

    if opt == "adam":
        print(f"{ds}  hidden_dims={hidden}  lr={lr_locked}")
    elif opt == "adamw":
        print(f"{ds}  AdamW  hidden_dims={hidden}  lr={lr_locked}  "
              f"weight_decay={knobs['weight_decay']}")
    else:
        print(f"{ds}  SGD  hidden_dims={hidden}  lr={lr_show}")
    print(f"batch sizes: {tuple(batch_sizes)}")

    rows, histories = [], {}
    for bs in batch_sizes:
        run = dict(knobs)
        run["batch_size"] = int(bs)
        if opt == "adam":
            banner = f"{ds}  Adam  lr={lr_locked}  batch_size={bs}  hidden_dims={hidden}"
        elif opt == "adamw":
            banner = f"{ds}  AdamW  lr={lr_locked}  batch_size={bs}"
        else:
            banner = f"{ds}  SGD  lr={lr_show}  batch_size={bs}"
        print(f"\n=== {banner} ===")
        got = _try_fit(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            knobs=run, skip_nan=skip_nan, skip_label=f"batch_size={bs}",
        )
        if got is None:
            continue
        bundle, m, t = got
        curve = best_epoch_from_history(bundle.history)
        n_params = sum(p.numel() for p in bundle.model.parameters())
        rows.append({
            "batch_size": int(bs),
            "train_RMSE": float(m["train_RMSE"]),
            "val_RMSE": float(m["val_RMSE"]),
            "best_epoch": int(curve["best_epoch"]),
            "best_val_RMSE": float(curve["best_val_RMSE"]),
            "val_RMSE_rise_after_best": float(curve["val_RMSE_rise_after_best"]),
            "train_time_s": float(t),
        })
        histories[bs] = bundle.history
        _print_run(m, t, curve, n_params=n_params if print_n_params else None)
        if opt == "adam":
            hyp = "With LR locked, a different batch size improves val RMSE"
            notes = (f"hidden_dims={hidden}  lr={lr_locked}  "
                     f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                     f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}")
        elif opt == "adamw":
            hyp = "With AdamW LR locked, a different batch size improves val RMSE"
            notes = (f"hidden_dims={hidden}  optimizer=adamw  lr={lr_locked}  "
                     f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                     f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}")
        else:
            hyp = "With SGD LR locked, a different batch size improves val RMSE"
            notes = (f"hidden_dims={hidden}  optimizer=sgd  lr={lr_show}  "
                     f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                     f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}")
        tracker.log(
            ds, f"{label} batch={bs}", m,
            hypothesis=hyp, decision="", notes=notes, train_time_s=t,
        )

    table = pd.DataFrame(rows)
    print(f"\n{ds} — {label} batch-size sweep (lower val_RMSE is better)")
    display(table)
    if table.empty:
        print("No finite SGD batch sizes in this grid.")
    else:
        best100 = table.sort_values(["val_RMSE", "batch_size"]).iloc[0]
        bestep = table.sort_values(["best_val_RMSE", "batch_size"]).iloc[0]
        print(f"Lowest epoch-100 val RMSE: batch_size={int(best100['batch_size'])}  "
              f"val_RMSE={best100['val_RMSE']:.4f}")
        print(f"Lowest best-epoch val RMSE: batch_size={int(bestep['batch_size'])}  "
              f"best_val_RMSE={bestep['best_val_RMSE']:.4f} "
              f"@ epoch {int(bestep['best_epoch'])}")

    stem = f"mlp_{opt}_batch"

    series = []
    for bs in batch_sizes:
        if bs not in histories:
            continue
        series.append((f"batch={bs}", histories[bs]))
    plot_lr = lr_show if sci else lr_locked
    _save_val_plot(
        art, stem, ds, "epoch", "val RMSE",
        f"{ds}: {label} batch size  hidden={hidden}  lr={plot_lr}",
        series,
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
    lr=None,
    batch_size=None,
    log_every=20,
):
    """Weight-decay sweep. Grid is assigned in the notebook cell."""
    from IPython.display import display

    knobs = _resolve_knobs(
        hidden_dims=hidden_dims, lr=lr, batch_size=batch_size, optimizer=optimizer,
    )
    hidden = knobs["hidden_dims"]
    lr_locked = knobs["lr"]
    bs = knobs["batch_size"]
    opt = knobs["optimizer"]
    label = _opt_label(opt)
    skip_nan = opt == "sgd"
    sci = opt == "sgd"
    lr_show = _fmt_sci(lr_locked) if sci else f"{lr_locked}"

    if opt == "adam":
        print(f"{ds}  hidden_dims={hidden}  lr={lr_locked}  batch_size={bs}")
        print(f"weight_decay grid: {tuple(weight_decays)}")
    elif opt == "adamw":
        print(f"{ds}  AdamW  hidden_dims={hidden}  lr={lr_locked}  batch_size={bs}")
        print(f"weight_decay grid: {tuple(weight_decays)}")
    else:
        print(f"{ds}  SGD  hidden_dims={hidden}  lr={lr_show}  batch_size={bs}")
        print("weight_decay grid:", [_fmt_sci(v) for v in weight_decays])

    rows, histories = [], {}
    for wd in weight_decays:
        run = dict(knobs)
        run["weight_decay"] = float(wd)
        wd_show = _fmt_sci(wd) if sci else f"{wd:g}"
        print(f"\n=== {ds}  {label}  weight_decay={wd_show} ===")
        got = _try_fit(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            knobs=run, skip_nan=skip_nan,
            skip_label=f"weight_decay={wd_show}",
        )
        if got is None:
            continue
        bundle, m, t = got
        curve = best_epoch_from_history(bundle.history)
        rows.append({
            "weight_decay": float(wd),
            "train_RMSE": float(m["train_RMSE"]),
            "val_RMSE": float(m["val_RMSE"]),
            "best_epoch": int(curve["best_epoch"]),
            "best_val_RMSE": float(curve["best_val_RMSE"]),
            "val_RMSE_rise_after_best": float(curve["val_RMSE_rise_after_best"]),
            "train_time_s": float(t),
        })
        histories[wd] = bundle.history
        _print_run(m, t, curve)
        if opt == "adam":
            hyp = ("With architecture, LR, and batch size locked, "
                   "weight decay improves val RMSE")
            notes = (f"hidden_dims={hidden}  lr={lr_locked}  batch_size={bs}  "
                     f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                     f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}")
        elif opt == "adamw":
            hyp = ("With architecture, LR, and batch size locked, "
                   "AdamW weight decay improves val RMSE")
            notes = (f"hidden_dims={hidden}  optimizer=adamw  lr={lr_locked}  "
                     f"batch_size={bs}  "
                     f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                     f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}")
        else:
            hyp = ("With architecture, LR, and batch size locked, "
                   "SGD weight decay improves val RMSE")
            notes = (f"hidden_dims={hidden}  optimizer=sgd  lr={lr_show}  "
                     f"batch_size={bs}  "
                     f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                     f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}")
        tracker.log(
            ds, f"{label} wd={wd_show}", m,
            hypothesis=hyp, decision="", notes=notes, train_time_s=t,
        )

    table = pd.DataFrame(rows)
    print(f"\n{ds} — {label} weight-decay sweep (lower val_RMSE is better)")
    show = table
    if sci and not table.empty:
        show = table.copy()
        show["weight_decay"] = table["weight_decay"].map(_fmt_sci)
        display(show)
    else:
        display(table)

    if table.empty:
        print("No finite SGD weight-decay values in this grid.")
    else:
        best100 = table.sort_values(["val_RMSE", "weight_decay"]).iloc[0]
        bestep = table.sort_values(["best_val_RMSE", "weight_decay"]).iloc[0]
        wd100 = _fmt_sci(best100["weight_decay"]) if sci else f"{best100['weight_decay']:g}"
        wdep = _fmt_sci(bestep["weight_decay"]) if sci else f"{bestep['weight_decay']:g}"
        print(f"Lowest epoch-100 val RMSE: weight_decay={wd100}  "
              f"val_RMSE={best100['val_RMSE']:.4f}")
        print(f"Lowest best-epoch val RMSE: weight_decay={wdep}  "
              f"best_val_RMSE={bestep['best_val_RMSE']:.4f} "
              f"@ epoch {int(bestep['best_epoch'])}")

    stem = f"mlp_{opt}_wd"

    series = []
    for wd in weight_decays:
        if wd not in histories:
            continue
        lab = f"wd={_fmt_sci(wd)}" if sci else f"wd={wd:g}"
        series.append((lab, histories[wd]))
    _save_val_plot(
        art, stem, ds, "epoch", "val RMSE",
        f"{ds}: {label} weight decay  hidden={hidden}  lr={lr_show}  batch={bs}",
        series,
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
    lr=None,
    batch_size=None,
    weight_decay=None,
    log_every=20,
):
    """SGD momentum sweep. Grid is assigned in the notebook cell."""
    from IPython.display import display

    knobs = _resolve_knobs(
        hidden_dims=hidden_dims, lr=lr, batch_size=batch_size,
        weight_decay=weight_decay, optimizer="sgd",
    )
    hidden = knobs["hidden_dims"]
    lr_locked = knobs["lr"]
    bs = knobs["batch_size"]
    wd = knobs["weight_decay"]
    lr_show = _fmt_sci(lr_locked)
    wd_show = _fmt_sci(wd)

    print(f"{ds}  SGD  hidden_dims={hidden}  lr={lr_show}  "
          f"batch_size={bs}  weight_decay={wd_show}")
    print(f"momentum grid: {tuple(momentums)}")

    rows, histories = [], {}
    for mom in momentums:
        run = dict(knobs)
        run["momentum"] = float(mom)
        print(f"\n=== {ds}  SGD  momentum={mom:g} ===")
        got = _try_fit(
            train_df, val_df, feature_cols, method=method,
            random_state=random_state, device=device, log_every=log_every,
            knobs=run, skip_nan=True, skip_label=f"momentum={mom:g}",
        )
        if got is None:
            continue
        bundle, m, t = got
        curve = best_epoch_from_history(bundle.history)
        rows.append({
            "momentum": float(mom),
            "train_RMSE": float(m["train_RMSE"]),
            "val_RMSE": float(m["val_RMSE"]),
            "best_epoch": int(curve["best_epoch"]),
            "best_val_RMSE": float(curve["best_val_RMSE"]),
            "val_RMSE_rise_after_best": float(curve["val_RMSE_rise_after_best"]),
            "train_time_s": float(t),
        })
        histories[mom] = bundle.history
        _print_run(m, t, curve)
        tracker.log(
            ds, f"SGD momentum={mom:g}", m,
            hypothesis=("With architecture, LR, batch size, and weight decay locked, "
                        "SGD momentum improves val RMSE"),
            decision="",
            notes=(f"hidden_dims={hidden}  optimizer=sgd  lr={lr_show}  "
                   f"batch_size={bs}  weight_decay={wd_show}  "
                   f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                   f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}"),
            train_time_s=t,
        )

    table = pd.DataFrame(rows)
    print(f"\n{ds} — SGD momentum sweep (lower val_RMSE is better)")
    display(table)
    if table.empty:
        print("No finite SGD momentum values in this grid.")
    else:
        best100 = table.sort_values(["val_RMSE", "momentum"]).iloc[0]
        bestep = table.sort_values(["best_val_RMSE", "momentum"]).iloc[0]
        print(f"Lowest epoch-100 val RMSE: momentum={best100['momentum']:g}  "
              f"val_RMSE={best100['val_RMSE']:.4f}")
        print(f"Lowest best-epoch val RMSE: momentum={bestep['momentum']:g}  "
              f"best_val_RMSE={bestep['best_val_RMSE']:.4f} "
              f"@ epoch {int(bestep['best_epoch'])}")

    stem = "mlp_sgd_momentum"

    series = []
    for mom in momentums:
        if mom not in histories:
            continue
        series.append((f"mom={mom:g}", histories[mom]))
    _save_val_plot(
        art, stem, ds, "epoch", "val RMSE",
        f"{ds}: SGD momentum  hidden={hidden}  lr={lr_show}  "
        f"batch={bs}  wd={wd_show}",
        series,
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
    batch_size=None,
    momentum=None,
    log_every=20,
    best=None,
):
    """LR × weight-decay grid. Grids are assigned in the notebook cell."""
    from IPython.display import display

    knobs = _resolve_knobs(
        hidden_dims=hidden_dims, batch_size=batch_size, momentum=momentum,
        optimizer=optimizer,
    )
    hidden = knobs["hidden_dims"]
    bs = knobs["batch_size"]
    opt = knobs["optimizer"]
    label = _opt_label(opt)
    skip_nan = opt == "sgd"
    sci = opt == "sgd"
    mom = knobs["momentum"]

    if opt == "adam":
        print(f"{ds}  hidden_dims={hidden}  batch_size={bs}")
        print(f"lr grid: {tuple(lrs)}")
        print(f"weight_decay grid: {tuple(weight_decays)}")
    elif opt == "adamw":
        print(f"{ds}  AdamW  hidden_dims={hidden}  batch_size={bs}")
        print(f"lr grid: {tuple(lrs)}")
        print(f"weight_decay grid: {tuple(weight_decays)}")
    else:
        print(f"{ds}  SGD  hidden_dims={hidden}  batch_size={bs}  momentum={mom:g}")
        print("lr grid:", [_fmt_sci(v) for v in lrs])
        print("weight_decay grid:", [_fmt_sci(v) for v in weight_decays])

    rows, histories = [], {}
    for lr in lrs:
        for wd in weight_decays:
            run = dict(knobs)
            run["lr"] = float(lr)
            run["weight_decay"] = float(wd)
            lr_show = _fmt_sci(lr) if sci else f"{lr:g}"
            wd_show = _fmt_sci(wd) if sci else f"{wd:g}"
            print(f"\n=== {ds}  {label} grid  lr={lr_show}  weight_decay={wd_show} ===")
            got = _try_fit(
                train_df, val_df, feature_cols, method=method,
                random_state=random_state, device=device, log_every=log_every,
                knobs=run, skip_nan=skip_nan,
                skip_label=f"lr={lr_show} wd={wd_show}",
            )
            if got is None:
                continue
            bundle, m, t = got
            curve = best_epoch_from_history(bundle.history)
            rows.append({
                "lr": float(lr),
                "weight_decay": float(wd),
                "train_RMSE": float(m["train_RMSE"]),
                "val_RMSE": float(m["val_RMSE"]),
                "best_epoch": int(curve["best_epoch"]),
                "best_val_RMSE": float(curve["best_val_RMSE"]),
                "val_RMSE_rise_after_best": float(curve["val_RMSE_rise_after_best"]),
                "train_time_s": float(t),
            })
            histories[(lr, wd)] = bundle.history
            _print_run(m, t, curve)
            if opt == "adam":
                hyp = "Joint Adam lr and weight decay improves val RMSE"
                notes = (f"hidden_dims={hidden}  batch_size={bs}  "
                         f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                         f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}")
            elif opt == "adamw":
                hyp = "Joint AdamW lr and weight decay improves val RMSE"
                notes = (f"hidden_dims={hidden}  optimizer=adamw  batch_size={bs}  "
                         f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                         f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}")
            else:
                hyp = "Joint SGD lr and weight decay improves val RMSE"
                notes = (f"hidden_dims={hidden}  optimizer=sgd  batch_size={bs}  "
                         f"momentum={mom:g}  "
                         f"best_val_RMSE={curve['best_val_RMSE']:.4f} "
                         f"@ epoch {curve['best_epoch']}/{curve['n_epochs']}")
            tracker.log(
                ds, f"{label} grid lr={lr_show} wd={wd_show}", m,
                hypothesis=hyp, decision="", notes=notes, train_time_s=t,
            )

    table = pd.DataFrame(rows)
    print(f"\n{ds} — {label} grid search (lower val_RMSE is better)")
    show = table
    if sci and not table.empty:
        show = table.copy()
        show["lr"] = table["lr"].map(_fmt_sci)
        show["weight_decay"] = table["weight_decay"].map(_fmt_sci)
        display(show)
    else:
        display(table)

    if table.empty:
        print("No finite SGD grid combinations.")
    else:
        best100 = table.sort_values(["val_RMSE", "lr", "weight_decay"]).iloc[0]
        bestep = table.sort_values(["best_val_RMSE", "lr", "weight_decay"]).iloc[0]
        lr100 = _fmt_sci(best100["lr"]) if sci else f"{best100['lr']:g}"
        wd100 = _fmt_sci(best100["weight_decay"]) if sci else f"{best100['weight_decay']:g}"
        lrep = _fmt_sci(bestep["lr"]) if sci else f"{bestep['lr']:g}"
        wdep = _fmt_sci(bestep["weight_decay"]) if sci else f"{bestep['weight_decay']:g}"
        print(f"Lowest epoch-100 val RMSE: lr={lr100}  "
              f"weight_decay={wd100}  "
              f"val_RMSE={best100['val_RMSE']:.4f}")
        print(f"Lowest best-epoch val RMSE: lr={lrep}  "
              f"weight_decay={wdep}  "
              f"best_val_RMSE={bestep['best_val_RMSE']:.4f} "
              f"@ epoch {int(bestep['best_epoch'])}")
        rec = {
            "hidden_dims": hidden,
            "lr": float(bestep["lr"]),
            "batch_size": int(bs),
            "weight_decay": float(bestep["weight_decay"]),
            "best_epoch": int(bestep["best_epoch"]),
            "best_val_RMSE": float(bestep["best_val_RMSE"]),
        }
        if opt == "sgd":
            rec["momentum"] = float(mom)
        if best is not None:
            best.setdefault(ds, {})[label] = rec

    stem = f"mlp_{opt}_grid"

    series = []
    for (lr, wd), hist in histories.items():
        lab = (
            f"lr={_fmt_sci(lr)} wd={_fmt_sci(wd)}" if sci else
            f"lr={lr:g} wd={wd:g}"
        )
        series.append((lab, hist))
    plot_title = f"{ds}: {label} grid  hidden={hidden}  batch={bs}"
    if opt == "sgd":
        plot_title = f"{ds}: SGD grid  hidden={hidden}  batch={bs}  mom={mom:g}"
    _save_val_plot(
        art, stem, ds, "epoch", "val RMSE", plot_title, series, legend_fontsize=8,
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
                "lr": f"{rec['lr']:g}",
                "batch_size": rec["batch_size"],
                "weight_decay": f"{rec['weight_decay']:g}",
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


_MLP_FIT_KEYS = (
    "hidden_dims", "dropout", "epochs", "batch_size", "lr",
    "weight_decay", "momentum",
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
    patience=100,
):
    """Retrain the chosen ``optim_best`` row and save the best validation weights."""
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

    fit_kw = {k: rec[k] for k in _MLP_FIT_KEYS if k in rec and rec[k] is not None}
    opt_name = _optim_name(optimizer)
    if opt_name != "adam":
        fit_kw["optimizer"] = opt_name
    if "hidden_dims" in fit_kw:
        fit_kw["hidden_dims"] = tuple(fit_kw["hidden_dims"])
    bundle, m, t = fit_eval(
        trd, vad, feats, method=method,
        random_state=random_state,
        device=device,
        log_every=log_every,
        early_stopping=early_stopping,
        patience=patience,
        **fit_kw,
    )
    path = Path(art) / "models" / f"mlp_{ds}_{label}.pt"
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
        "early_stopping": True,
        "patience": int(patience),
    }, path)
    print("saved", path.resolve())
    print(ev.format_metrics(m))
    print(f"train_time_s={t:.2f}")
    return path, bundle, te


def train_winners_and_save(
    *,
    optim_best,
    mlp_data,
    data_dir,
    art,
    random_state,
    device,
    clip_value=125,
    patience=100,
    log_every=20,
):
    """
    Train the winning optimizer in ``optim_best`` for FD001-FD004,
    with early stopping, and save the best validation weights.

    ``mlp_data`` is expected to contain the prepared train/validation
    frames, feature columns, scaling method, and optional regime standardizer
    for each dataset, matching the notebook's existing MLP workflow.
    """
    from pathlib import Path
    from utils.preprocessing import labelled_splits, RegimeStandardizer
    from utils import constants as C

    saved_paths = {}

    for ds in ("FD001", "FD002", "FD003", "FD004"):
        if ds not in mlp_data:
            raise KeyError(f"{ds} not found in mlp_data")
        if ds not in optim_best:
            raise KeyError(f"{ds} not found in optim_best")

        available = list(optim_best[ds].keys())
        winner = min(
            available,
            key=lambda lab: optim_best[ds][lab]["best_val_RMSE"],
        )
        label = _optim_label(winner)
        rec = dict(optim_best[ds][label])

        cfg = mlp_data[ds]
        feats = list(cfg["feats"])
        method = cfg["method"]

        # Prefer the already-prepared train/validation frames from mlp_data.
        trd = cfg["trd"]
        vad = cfg["vad"]

        regime_std = cfg.get("regime_std")
        if regime_std is not None:
            # mlp_data should already contain the regime-transformed frames.
            # Keep the same feature list used by that configuration.
            feats = list(cfg["feats"])

        fit_kw = {
            k: rec[k]
            for k in _MLP_FIT_KEYS
            if k in rec and rec[k] is not None
        }
        fit_kw["optimizer"] = _optim_name(winner)
        if "hidden_dims" in fit_kw:
            fit_kw["hidden_dims"] = tuple(fit_kw["hidden_dims"])

        print(
            f"{ds}: winner={winner}  "
            f"hidden_dims={fit_kw.get('hidden_dims')}  "
            f"lr={fit_kw.get('lr')}  "
            f"batch_size={fit_kw.get('batch_size')}  "
            f"weight_decay={fit_kw.get('weight_decay')}  "
            f"regime={'yes' if regime_std is not None else 'no'}"
        )

        bundle, m, t = fit_eval(
            trd,
            vad,
            feats,
            method=method,
            random_state=random_state,
            device=device,
            log_every=log_every,
            early_stopping=True,
            patience=patience,
            **fit_kw,
        )

        path = Path(art) / "models" / f"mlp_{ds}_{label}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "state_dict": bundle.model.state_dict(),
                "rec": rec,
                "feature_cols": feats,
                "scale_method": method,
                "ds": ds,
                "optimizer": label,
                "scaler": bundle.scaler,
                "regime_std": regime_std,
                "clip_value": clip_value,
                "best_epoch": bundle.best_epoch,
                "best_val_RMSE": bundle.best_val_rmse,
                "early_stopping": True,
                "patience": int(patience),
            },
            path,
        )

        saved_paths[ds] = path
        print(
            f"  saved {path.name}  "
            f"best_epoch={bundle.best_epoch}  "
            f"best_val_RMSE={bundle.best_val_rmse:.4f}"
        )
        print(f"  {ev.format_metrics(m)}")
        print(f"  train_time_s={t:.2f}")
        print()

    return saved_paths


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
    model = RULMLP(
        in_dim=len(feats),
        hidden_dims=tuple(rec["hidden_dims"]),
        dropout=float(rec.get("dropout") or 0.0),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    bundle = FittedMLP(
        model,
        ckpt.get("scaler"),
        device,
        history=pd.DataFrame(),
        best_epoch=ckpt.get("best_epoch"),
        best_val_rmse=ckpt.get("best_val_RMSE"),
    )
    print("loaded", path.resolve())
    return bundle, ckpt


def test_saved_winners(
    saved_paths,
    *,
    data_dir,
    device=None,
):
    """
    Load saved winner checkpoints for FD001-FD004 and run official
    last-cycle test RMSE + NASA score.
    """
    from utils.preprocessing import labelled_splits

    if device is None:
        device = get_device()

    test_results = {}

    for ds, path in saved_paths.items():
        bundle, ckpt = load_model(path, device=device)

        _, _, _, _, _, te = labelled_splits(
            ds,
            data_dir,
            clip_value=ckpt.get("clip_value", 125),
        )

        if ckpt.get("regime_std") is not None:
            te = ckpt["regime_std"].transform(te)

        feats = list(ckpt["feature_cols"])

        print(f"\n=== {ds} ===")
        print(
            f"optimizer={ckpt.get('optimizer')}  "
            f"best epoch={ckpt.get('best_epoch')}  "
            f"best val RMSE={ckpt.get('best_val_RMSE')}"
        )

        rmse = run_official_test(bundle, te, feats)
        test_results[ds] = rmse

    print("\nFinal test RMSE by dataset:")
    for ds, rmse in test_results.items():
        print(f"  {ds}: {rmse:.4f}")

    return test_results


def run_official_test(bundle, test_df, feature_cols, target="RUL"):
    """Official last-cycle test RMSE and NASA score (same clip as training)."""
    last = ev.last_cycle_rows(test_df)
    X, y = make_xy(last, feature_cols, target)
    pred = bundle.predict(X)
    rmse = ev.rmse(y, pred)
    nasa = ev.nasa_score(y, pred)
    print(f"TEST last-cycle RMSE={rmse:.4f}")
    print(f"TEST last-cycle NASA={nasa:.4f}")
    return rmse
