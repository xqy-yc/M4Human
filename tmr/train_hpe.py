"""Train the direct HPE joint head on frozen RT-Mesh cache."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tmr.hpe_head import JointHead
from tmr.train_tmr import stack_params


class HpeDataset(Dataset):
    def __init__(self, features, params, joints):
        self.features = torch.from_numpy(np.ascontiguousarray(features)).float()
        self.params = torch.from_numpy(np.ascontiguousarray(params)).float()
        self.joints = torch.from_numpy(np.ascontiguousarray(joints)).float()

    def __len__(self):
        return len(self.features)

    def __getitem__(self, i):
        return self.features[i], self.params[i], self.joints[i]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=str(ROOT / "tmr_cache"))
    parser.add_argument("--scale", default="p3")
    parser.add_argument("--split", default="s3")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=6)
    args = parser.parse_args()
    torch.manual_seed(42); np.random.seed(42); torch.cuda.manual_seed_all(42)
    torch.cuda.set_device(0)
    cache = Path(args.cache_dir)
    tr = np.load(cache / f"{args.scale}_{args.split}_train.npz")
    va = np.load(cache / f"{args.scale}_{args.split}_val.npz")
    tr_feat, tr_par, tr_j = tr["features"].astype(np.float32), stack_params(tr), tr["gt_joints"] * 1000.0
    va_feat, va_par, va_j = va["features"].astype(np.float32), stack_params(va), va["gt_joints"] * 1000.0
    tr_loader = DataLoader(HpeDataset(tr_feat, tr_par, tr_j), batch_size=args.batch_size,
                           shuffle=True, num_workers=0)
    va_loader = DataLoader(HpeDataset(va_feat, va_par, va_j), batch_size=args.batch_size,
                           shuffle=False, num_workers=0)
    model = JointHead().cuda()
    model.param_mean.copy_(torch.tensor(tr_par.mean(0), dtype=torch.float32))
    model.param_std.copy_(torch.tensor(tr_par.std(0) + 1e-4, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = float("inf"); patience = 0; history = []; t0 = time.time()
    best_path = cache / "hpe_head_best.pt"
    for epoch in range(1, args.epochs + 1):
        model.train(); s = 0.0; n = 0
        for f, p, j in tr_loader:
            f, p, j = f.cuda(), p.cuda(), j.cuda()
            pred = model(f, p)
            loss = F.smooth_l1_loss(pred, j) + 0.1 * (torch.linalg.vector_norm(pred - j, dim=-1).mean() / 1000.0)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            s += float(loss.detach()) * len(j); n += len(j)
        model.eval(); sval = 0.0; nv = 0
        with torch.no_grad():
            for f, p, j in va_loader:
                f, p, j = f.cuda(), p.cuda(), j.cuda()
                pred = model(f, p)
                loss = F.smooth_l1_loss(pred, j) + 0.1 * (torch.linalg.vector_norm(pred - j, dim=-1).mean() / 1000.0)
                sval += float(loss.detach()) * len(j); nv += len(j)
        trl, val = s / max(1, n), sval / max(1, nv)
        history.append({"epoch": epoch, "train_loss": trl, "val_loss": val})
        print(f"epoch {epoch:03d} train={trl:.4f} val={val:.4f} elapsed={time.time()-t0:.1f}s", flush=True)
        if val < best:
            best = val; patience = 0
            torch.save({"model": model.state_dict(), "args": vars(args), "best_val": best}, best_path)
        else:
            patience += 1
            if patience >= args.patience:
                print("early stopping", flush=True); break
    (cache / "hpe_history.json").write_text(json.dumps(history, indent=2))
    print("best", best, best_path)


if __name__ == "__main__":
    main()
