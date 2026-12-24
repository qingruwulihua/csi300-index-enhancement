from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEEDS = [42, 102, 202, 302, 402]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class IntradayResCNN1D(nn.Module):
    """Lightweight 1D-CNN (~10k params) predicting Stage-1 Alpha158 OOF residual from 48 5-min bars."""

    def __init__(self, in_channels: int = 3, hidden: int = 16, dropout: float = 0.20) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2),
            nn.GroupNorm(4, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GroupNorm(4, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # [global_avg(16), open_avg_0_6(16), tail_avg_42_48(16), a3_rank(1)] = 49
        self.head = nn.Sequential(
            nn.Linear(hidden * 3 + 1, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x_bars: torch.Tensor, a3_rank: torch.Tensor) -> torch.Tensor:
        h = self.conv(x_bars)
        g_pool = h.mean(dim=2)
        o_pool = h[:, :, :6].mean(dim=2)
        t_pool = h[:, :, 42:].mean(dim=2)
        feat = torch.cat([g_pool, o_pool, t_pool, a3_rank.unsqueeze(1)], dim=1)
        return self.head(feat).squeeze(1)


def sanitize_inputs(bars: np.ndarray, rank: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    x = np.nan_to_num(bars.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    r = np.nan_to_num(rank.astype(np.float32, copy=False), nan=0.5, posinf=1.0, neginf=0.0)
    return torch.from_numpy(x), torch.from_numpy(r)


def predict_in_batches(
    model: nn.Module,
    x_t: torch.Tensor,
    r_t: torch.Tensor,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x_t), batch_size):
            xb = x_t[i : i + batch_size].to(device, non_blocking=True)
            rb = r_t[i : i + batch_size].to(device, non_blocking=True)
            outs.append(model(xb, rb).cpu().numpy())
    return np.concatenate(outs, axis=0) if outs else np.empty(0, dtype=np.float32)


def fit_and_predict_5seed(
    x_bars: np.ndarray,
    a3_rank: np.ndarray,
    y_res: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    epochs: int = 25,
    batch_size: int = 1024,
    patience: int = 5,
    seeds: list[int] = SEEDS,
) -> tuple[np.ndarray, list[dict]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tr, r_tr = sanitize_inputs(x_bars[train_mask], a3_rank[train_mask])
    y_tr = torch.from_numpy(y_res[train_mask].astype(np.float32))
    x_va, r_va = sanitize_inputs(x_bars[val_mask], a3_rank[val_mask])
    y_va = torch.from_numpy(y_res[val_mask].astype(np.float32))
    x_te, r_te = sanitize_inputs(x_bars[test_mask], a3_rank[test_mask])

    train_ds = TensorDataset(x_tr, r_tr, y_tr)
    criterion = nn.SmoothL1Loss(beta=1.0)
    test_preds = []
    logs = []

    for seed in seeds:
        set_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)
        model = IntradayResCNN1D().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

        best_val = float("inf")
        best_state = None
        stale = 0
        best_ep = 0

        for ep in range(1, epochs + 1):
            model.train()
            tr_loss_sum = 0.0
            tr_n = 0
            for xb, rb, yb in loader:
                xb = xb.to(device, non_blocking=True)
                rb = rb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                pred = model(xb, rb)
                loss = criterion(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tr_loss_sum += float(loss.item()) * len(yb)
                tr_n += len(yb)
            sched.step()

            # Chronological inner validation loss
            va_pred = predict_in_batches(model, x_va, r_va, device)
            va_loss = float(criterion(torch.from_numpy(va_pred), y_va).item())
            if va_loss < best_val - 1e-6:
                best_val = va_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
                best_ep = ep
            else:
                stale += 1
                if stale >= patience:
                    break

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        p_te = predict_in_batches(model, x_te, r_te, device)
        test_preds.append(p_te)
        logs.append({"seed": int(seed), "best_epoch": int(best_ep), "best_val_loss": round(best_val, 6)})
        print(f"  seed={seed} best_epoch={best_ep} best_val_loss={best_val:.6f}", flush=True)

    ens_pred = np.mean(np.stack(test_preds, axis=0), axis=0).astype(np.float32)
    return ens_pred, logs


def run_dev(data_path: Path, out_path: Path, epochs: int) -> None:
    d = np.load(data_path)
    bars = d["bars"]
    out = {}
    for fold in ("2024", "2025"):
        print(f"=== Training IntradayResCNN1D on Fold {fold} (device={'cuda' if torch.cuda.is_available() else 'cpu'}) ===", flush=True)
        a3_rank = d[f"f{fold}_a3_rank"]
        y_res = d[f"f{fold}_y_res"]
        tr_m = d[f"f{fold}_train_mask"].astype(bool)
        va_m = d[f"f{fold}_val_mask"].astype(bool)
        te_m = d[f"f{fold}_test_mask"].astype(bool)
        pred, logs = fit_and_predict_5seed(bars, a3_rank, y_res, tr_m, va_m, te_m, epochs=epochs)
        out[f"pred_{fold}"] = pred
        out[f"test_idx_{fold}"] = np.flatnonzero(te_m).astype(np.int64)
        print(f"Fold {fold} done: n_train={int(tr_m.sum())}, n_val={int(va_m.sum())}, n_test={int(te_m.sum())}, logs={logs}", flush=True)
    np.savez_compressed(out_path, **out)
    print(f"Saved dev predictions to {out_path}", flush=True)


def run_blind2026(data_path: Path, out_path: Path, epochs: int) -> None:
    d = np.load(data_path)
    bars = d["bars"]
    a3_rank = d["a3_rank"]
    y_res = d["y_res"]
    tr_m = d["train_mask"].astype(bool)
    va_m = d["val_mask"].astype(bool)
    te_m = d["test_mask"].astype(bool)
    print(f"=== Training IntradayResCNN1D on 2026 Blind Fold (device={'cuda' if torch.cuda.is_available() else 'cpu'}) ===", flush=True)
    pred, logs = fit_and_predict_5seed(bars, a3_rank, y_res, tr_m, va_m, te_m, epochs=epochs)
    np.savez_compressed(
        out_path,
        pred_2026=pred,
        test_idx_2026=np.flatnonzero(te_m).astype(np.int64),
    )
    print(f"Saved 2026 predictions to {out_path} (n_train={int(tr_m.sum())}, n_val={int(va_m.sum())}, n_test={int(te_m.sum())}, logs={logs})", flush=True)


def smoke_test() -> None:
    rng = np.random.default_rng(7)
    n = 600
    bars = rng.normal(0.0, 1.0, size=(n, 3, 48)).astype(np.float32)
    rank = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    y = (0.1 * bars[:, 0, 42:].mean(axis=1) + rng.normal(0.0, 0.5, size=n)).astype(np.float32)
    tr = np.zeros(n, dtype=bool); tr[:360] = True
    va = np.zeros(n, dtype=bool); va[360:480] = True
    te = np.zeros(n, dtype=bool); te[480:] = True
    pred, logs = fit_and_predict_5seed(bars, rank, y, tr, va, te, epochs=2, batch_size=128, seeds=[42, 102])
    assert pred.shape == (120,) and np.isfinite(pred).all() and len(logs) == 2
    n_params = sum(p.numel() for p in IntradayResCNN1D().parameters())
    print(f"[PASS] colab_train_cnn1d smoke test passed (params={n_params}, pred_std={pred.std():.4f}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/Evaluate lightweight 1D-CNN on Stage-1 Alpha158 OOF residuals.")
    parser.add_argument("--mode", choices=["dev", "blind2026"], default="dev")
    parser.add_argument("--input", type=Path, default=Path("cnn1d_dev_2022_2025.npz"))
    parser.add_argument("--output", type=Path, default=Path("cnn1d_dev_preds_2024_2025.npz"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        smoke_test()
    elif args.mode == "dev":
        run_dev(args.input, args.output, args.epochs)
    else:
        run_blind2026(args.input, args.output, args.epochs)


if __name__ == "__main__":
    main()
