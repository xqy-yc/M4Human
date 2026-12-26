"""Train the Temporal Motion Refiner on cached RT-Mesh features."""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sources.Train_and_model_loss import rot_loss
from tmr.model import PARAM_DIM, TemporalMotionRefiner


def stack_params(data):
    return np.concatenate(
        [
            data["pred_betas"],
            data["pred_pose_body"],
            data["pred_root_orient"],
            data["pred_trans"],
        ],
        axis=1,
    ).astype(np.float32)


def stack_targets(data):
    return np.concatenate(
        [
            data["gt_betas"],
            data["gt_pose_body"],
            data["gt_root_orient"],
            data["gt_trans"],
        ],
        axis=1,
    ).astype(np.float32)


def build_windows(indicator, window):
    n = len(indicator)
    out = np.zeros((n, window), dtype=np.int64)
    groups = defaultdict(list)
    for i, (s, a, f) in enumerate(indicator):
        groups[(int(s), int(a))].append(i)
    for idxs in groups.values():
        idxs.sort(key=lambda i: int(indicator[i, 2]))
        for pos, global_idx in enumerate(idxs):
            for j in range(window):
                src_pos = max(0, pos - window + 1 + j)
                out[global_idx, j] = idxs[src_pos]
    return out


class WindowDataset(Dataset):
    def __init__(self, features, params, targets, windows):
        self.features = torch.from_numpy(np.ascontiguousarray(features)).float()
        self.params = torch.from_numpy(np.ascontiguousarray(params)).float()
        self.targets = torch.from_numpy(np.ascontiguousarray(targets)).float()
        self.windows = torch.from_numpy(windows).long()

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        idx = self.windows[i]
        return self.features[idx], self.params[idx], self.targets[i]


def tmr_loss(refined, delta, target):
    betas = F.l1_loss(refined[:, :10], target[:, :10])
    pose = F.mse_loss(refined[:, 10:73], target[:, 10:73])
    root = rot_loss(refined[:, 73:76], target[:, 73:76])
    trans = F.mse_loss(refined[:, 76:79], target[:, 76:79])
    total = 0.3 * betas + 15.0 * pose + 1.0 * root + 10.0 * trans
    total = total + 1e-3 * delta.pow(2).mean()
    return total, {
        "betas": float(betas.detach()),
        "pose": float(pose.detach()),
        "root": float(root.detach()),
        "trans": float(trans.detach()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=str(ROOT / "tmr_cache"))
    parser.add_argument("--scale", default="p3")
    parser.add_argument("--split", default="s3")
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    torch.cuda.set_device(0)

    cache = Path(args.cache_dir)
    train_npz = np.load(cache / f"{args.scale}_{args.split}_train.npz")
    val_npz = np.load(cache / f"{args.scale}_{args.split}_val.npz")
    train_features = train_npz["features"].astype(np.float32)
    train_params = stack_params(train_npz)
    train_targets = stack_targets(train_npz)
    val_features = val_npz["features"].astype(np.float32)
    val_params = stack_params(val_npz)
    val_targets = stack_targets(val_npz)
    train_windows = build_windows(train_npz["indicator"], args.window)
    val_windows = build_windows(val_npz["indicator"], args.window)

    train_ds = WindowDataset(train_features, train_params, train_targets, train_windows)
    val_ds = WindowDataset(val_features, val_params, val_targets, val_windows)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = TemporalMotionRefiner(window=args.window).cuda()
    mean = torch.tensor(train_params.mean(0), dtype=torch.float32)
    std = torch.tensor(train_params.std(0) + 1e-4, dtype=torch.float32)
    model.param_mean.copy_(mean)
    model.param_std.copy_(std)
    print("TMR params(M):", round(sum(p.numel() for p in model.parameters()) / 1e6, 3))

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = float("inf")
    patience = 0
    history = []
    best_path = cache / "tmr_best.pt"
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_sum, train_n = 0.0, 0
        for feat, par, target in train_loader:
            feat = feat.cuda(non_blocking=True)
            par = par.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            refined, delta = model(feat, par)
            loss, _ = tmr_loss(refined, delta, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_sum += float(loss.detach()) * len(target)
            train_n += len(target)
        model.eval()
        val_sum, val_n = 0.0, 0
        with torch.no_grad():
            for feat, par, target in val_loader:
                feat = feat.cuda(non_blocking=True)
                par = par.cuda(non_blocking=True)
                target = target.cuda(non_blocking=True)
                refined, delta = model(feat, par)
                loss, _ = tmr_loss(refined, delta, target)
                val_sum += float(loss.detach()) * len(target)
                val_n += len(target)
        train_loss = train_sum / max(1, train_n)
        val_loss = val_sum / max(1, val_n)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch {epoch:03d} train={train_loss:.5f} val={val_loss:.5f} elapsed={time.time()-t0:.1f}s", flush=True)
        if val_loss < best:
            best = val_loss
            patience = 0
            torch.save({"model": model.state_dict(), "args": vars(args), "best_val": best}, best_path)
        else:
            patience += 1
            if patience >= args.patience:
                print("early stopping", flush=True)
                break
    with open(cache / "tmr_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"best val={best:.5f}, saved {best_path}")


if __name__ == "__main__":
    main()
