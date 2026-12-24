"""Expanding annual forecasts using only the observed 5-minute bars.

python v4/deep.py --input data/v4/panel.npz --output data/v4/deep.npz
python v4/deep.py --smoke --device cpu

Uses one CNN for today's 3D forecast and an independent CNN + causal TCN
for 1D/3D/5D forecasts. No early stopping or target-based scoring filter.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

YEARS = (2024, 2025, 2026)
SEEDS = (42, 102)
EPOCHS = 6
LOOKBACK = 5
DAYS_PER_BATCH = 8
KEYS = ("cnn", "tcn1", "tcn3", "tcn5")


def history(panel):
    """One-based positions into padded bars. Missing stock-days stay zero."""
    date, stock, day = (panel[k] for k in ("date", "stock", "day"))
    n = len(date)
    for k, shape in dict(date=(n,), stock=(n,), day=(n,), bars=(n, 48, 3),
                         y=(n, 4), end=(n, 4)).items():
        if panel[k].shape != shape:
            raise ValueError(f"{k}: expected {shape}, got {panel[k].shape}")
    days, d = np.unique(day, return_inverse=True)
    _, s = np.unique(stock, return_inverse=True)
    if not n or not np.array_equal(d, np.unique(date, return_inverse=True)[1]):
        raise ValueError("day must correspond to date in increasing order")
    grid = np.zeros((len(days), s.max() + 1), dtype=np.int64)
    grid[d, s] = np.arange(1, n + 1)
    if np.count_nonzero(grid) != n:
        raise ValueError("Duplicate stock-day")
    wanted = day.astype(np.int64)[:, None] + np.arange(1 - LOOKBACK, 1)
    i = np.searchsorted(days, wanted)
    return np.where(days[i] == wanted, grid[i, s[:, None]], 0)


def training_targets(panel, year):
    cutoff = year * 10000 + 101
    date = panel["date"][:, None]
    y, end = panel["y"][:, :3], panel["end"][:, :3]
    valid = (date < cutoff) & (date < end) & (end < cutoff) & np.isfinite(y)
    if not valid.any(0).all():
        raise ValueError(f"{year}: at least one horizon has no mature training labels")
    return np.where(valid, y, 0).astype(np.float32), valid


class Forecaster(nn.Module):
    def __init__(self, temporal):
        super().__init__()
        self.temporal = temporal
        self.encoder = nn.Sequential(
            nn.Conv1d(3, 16, 5, padding=2), nn.GELU(),
            nn.Conv1d(16, 16, 3, padding=1, stride=2), nn.GELU(),
            # Pool four portions of the trading day separately.
            nn.AvgPool1d(6), nn.Flatten(), nn.Linear(64, 24), nn.LayerNorm(24),
        )
        if temporal:
            # Valid convolutions consume exactly five dates and end at t.
            self.tcn = nn.Sequential(
                nn.Conv1d(25, 24, 3), nn.GELU(),
                nn.Conv1d(24, 24, 2, dilation=2), nn.GELU(),
            )
        self.head = nn.Sequential(nn.Linear(24, 24), nn.GELU(),
                                  nn.Dropout(0.15), nn.Linear(24, 3 if temporal else 1))

    def forward(self, bars, ids):
        b, length = ids.shape
        x = bars.index_select(0, ids.reshape(-1))
        h = self.encoder(x).reshape(b, length, 24)
        today = h[:, -1]
        if self.temporal:
            valid = (ids != 0).unsqueeze(-1).to(h.dtype)
            seq = torch.cat((h * valid, valid), dim=-1)
            today = today + self.tcn(seq.transpose(1, 2)).squeeze(-1)
        return self.head(today)


def batches(groups, rng):
    """Shuffle dates, then pair each stock with its next random same-date peer."""
    order = rng.permutation(len(groups))
    for start in range(0, len(groups), DAYS_PER_BATCH):
        chunk = [rng.permutation(groups[j]) for j in order[start:start + DAYS_PER_BATCH]]
        rows = np.concatenate(chunk)
        ends = np.cumsum([len(part) for part in chunk])
        peer = np.arange(1, len(rows) + 1)
        peer[ends - 1] = np.r_[0, ends[:-1]]
        yield rows, peer


def objective(pred, y, valid, peer):
    err = F.smooth_l1_loss(pred, y, reduction="none")
    sign = (y - y[peer]).sign()
    pairs = valid & valid[peer] & (sign != 0)
    rank = F.softplus(-sign * (pred - pred[peer]))
    reg_loss = (err * valid).sum(0) / valid.sum(0).clamp_min(1)
    rank_loss = (rank * pairs).sum(0) / pairs.sum(0).clamp_min(1)
    return (reg_loss + 0.25 * rank_loss).mean()


def fit(bars, history_ids, dates, targets, valid, score, temporal, seed, epochs):
    start = time.monotonic()
    device = bars.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Forecaster(temporal).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    if not temporal:
        targets, valid = targets[:, 1:2], valid[:, 1:2]
        history_ids = history_ids[:, -1:]
    y = torch.as_tensor(targets, device=device)
    mask = torch.as_tensor(valid, device=device)
    rows = np.flatnonzero(valid.any(axis=1))
    rows = rows[np.argsort(dates[rows], kind="stable")]
    groups = np.split(rows, np.flatnonzero(np.diff(dates[rows])) + 1)
    for _ in range(epochs):
        for idx, peer in batches(groups, rng):
            idx = torch.as_tensor(idx, device=device)
            peer = torch.as_tensor(peer, device=device)
            opt.zero_grad(set_to_none=True)
            pred = model(bars, history_ids[idx])
            loss = objective(pred, y[idx], mask[idx], peer)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        scheduler.step()
    model.eval()
    with torch.inference_mode():
        out = [model(bars, history_ids[torch.as_tensor(score[i:i+2048], device=device)])
               for i in range(0, len(score), 2048)]
        result = torch.cat(out).cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite predictions")
    print(f"  {'TCN' if temporal else 'CNN'} seed={seed} epochs={epochs} "
          f"seconds={time.monotonic()-start:.1f}", flush=True)
    return result


def save(path, **arrays):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
    temp.replace(path)


def run(panel, device, output=None, fingerprint=None, epochs=EPOCHS):
    ids = torch.as_tensor(history(panel), device=device)
    # The amount-share channel is a fraction. 0.01 excess share becomes 0.5.
    x = np.nan_to_num(panel["bars"].astype(np.float32), nan=0., posinf=0., neginf=0.)
    x[:, :, 1] *= 50.
    bars = torch.as_tensor(np.pad(x.transpose(0, 2, 1), ((1, 0), (0, 0), (0, 0))),
                           device=device).contiguous()
    del x
    dates = panel["date"]
    pred = np.full((len(dates), len(KEYS)), np.nan, np.float32)
    for year in YEARS:
        score = np.flatnonzero(dates // 10000 == year)
        if not len(score):
            raise ValueError(f"No scoring rows in {year}")
        y, valid = training_targets(panel, year)
        print(f"year={year} device={device} n_score={len(score)} "
              f"n_train={valid.sum(0).tolist()} "
              f"last_maturity={np.where(valid, panel['end'][:, :3], 0).max(0).tolist()}",
              flush=True)
        if output is not None:
            cache = output.with_name(f"{output.stem}.{year}.npz")
            if cache.exists():
                with np.load(cache, allow_pickle=False) as z:
                    if (z["fingerprint"].item() == fingerprint
                            and np.array_equal(score, z["index"])
                            and z["pred"].shape == (len(score), len(KEYS))
                            and np.isfinite(z["pred"]).all()):
                        pred[score] = z["pred"]
                        print(f"  resumed {cache}", flush=True)
                        continue
        parts = []
        for temporal in (False, True):
            estimates = [fit(bars, ids, dates, y, valid, score, temporal, seed, epochs)
                         for seed in SEEDS]
            parts.append(np.mean(estimates, axis=0))
        pred[score] = np.column_stack(parts)
        if output is not None:
            save(cache, fingerprint=fingerprint, index=score, pred=pred[score])
    result = dict(zip(KEYS, pred.T))
    if output is not None:
        save(output, **result)
    return result


def smoke(device):
    rng = np.random.default_rng(13)
    cal = np.array([year * 10000 + 101 + i for year in (2023, *YEARS) for i in range(12)])
    day, stock = np.indices((len(cal), 12)).reshape(2, -1)
    rows = rng.permutation(np.flatnonzero((day != 11) | (stock != 0)))
    day, stock = day[rows], stock[rows]
    n = len(day)
    end = np.r_[cal, 99999999][np.minimum(day[:, None] + [2, 4, 6, 11], len(cal))]
    y = rng.normal(size=(n, 4)).astype("f4")
    y[end == 99999999] = np.nan
    bars = rng.normal(size=(n, 48, 3)).astype("f2")
    bars[:, :, 1] /= 50
    panel = dict(date=cal[day], day=day, stock=stock, bars=bars, y=y, end=end)
    ids = history(panel)
    assert np.all(ids[:, -1] == np.arange(n) + 1)
    assert ids[(stock == 0) & (day == 12), -2].item() == 0
    for t in range(LOOKBACK):
        present = ids[:, t] > 0
        pos = ids[present, t] - 1
        assert np.array_equal(stock[pos], stock[present])
        assert np.array_equal(day[pos], day[present] + t - LOOKBACK + 1)
    for year in YEARS:
        targets, valid = training_targets(panel, year)
        assert np.array_equal(valid, day[:, None] + [2, 4, 6] < (year-2023)*12)
        assert (targets[~valid] == 0).all()
    for idx, peer in batches(np.split(np.argsort(day), np.cumsum(np.bincount(day))[:-1]), rng):
        assert np.array_equal(day[idx], day[idx[peer]])
    result = run(panel, device, epochs=1)
    assert tuple(result) == KEYS
    for prediction in result.values():
        assert np.array_equal(np.isfinite(prediction), day >= 12)
        assert prediction[day >= 12].std() > 0
    print("PASS synthetic history, maturity, same-date ranking, annual forecasts and row order")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("panel.npz"))
    parser.add_argument("--output", type=Path, default=Path("deep.npz"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    if args.smoke:
        smoke(device)
        return
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Input and output paths must differ")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(Path(__file__).read_bytes())
    with args.input.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    with np.load(args.input, allow_pickle=False) as z:
        panel = {k: z[k] for k in ("date", "stock", "day", "bars", "y", "end")}
    print(f"torch={torch.__version__} sha256(code+panel)={digest.hexdigest()}", flush=True)
    run(panel, device, args.output, digest.hexdigest())
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
