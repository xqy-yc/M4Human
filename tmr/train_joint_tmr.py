"""Temporal refinement of direct HPE joint predictions (TMR-J)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tmr.hpe_head import JointHead
from tmr.model import TemporalMotionRefiner
from tmr.train_tmr import WindowDataset, build_windows, stack_params


def load_head(path):
    h = JointHead().cuda()
    st = torch.load(path, map_location="cpu")
    h.load_state_dict(st["model"] if "model" in st else st)
    h.eval()
    return h


def head_predictions(head, data, batch=512):
    feat = torch.from_numpy(data["features"].astype(np.float32))
    par = torch.from_numpy(stack_params(data))
    preds = []
    with torch.no_grad():
        for i in range(0, len(feat), batch):
            preds.append(head(feat[i:i+batch].cuda(), par[i:i+batch].cuda()).view(len(feat[i:i+batch]), -1).cpu())
    return torch.cat(preds, 0).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", default=str(ROOT / "tmr_cache"))
    p.add_argument("--head", default=str(ROOT / "tmr_cache" / "hpe_head_best.pt"))
    p.add_argument("--scale", default="p3"); p.add_argument("--split", default="s3")
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--patience", type=int, default=6)
    args = p.parse_args()
    torch.manual_seed(42); np.random.seed(42); torch.cuda.set_device(0)
    cache = Path(args.cache_dir)
    head = load_head(args.head)
    arrays = {}
    for split in ["train", "val", "test"]:
        d = np.load(cache / f"{args.scale}_{args.split}_{split}.npz")
        arrays[split] = {
            "features": d["features"].astype(np.float32),
            "joints": head_predictions(head, d),
            "targets": (d["gt_joints"] * 1000.0).reshape(len(d["gt_joints"]), -1).astype(np.float32),
            "indicator": d["indicator"],
        }
    tr, va, te = arrays["train"], arrays["val"], arrays["test"]
    trw = build_windows(tr["indicator"], args.window)
    vaw = build_windows(va["indicator"], args.window)
    tew = build_windows(te["indicator"], args.window)
    tr_ds = WindowDataset(tr["features"], tr["joints"], tr["targets"], trw)
    va_ds = WindowDataset(va["features"], va["joints"], va["targets"], vaw)
    te_ds = WindowDataset(te["features"], te["joints"], te["targets"], tew)
    trl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    tel = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = TemporalMotionRefiner(param_dim=66, window=args.window).cuda()
    model.param_mean.copy_(torch.tensor(tr["joints"].mean(0), dtype=torch.float32))
    model.param_std.copy_(torch.tensor(tr["joints"].std(0) + 1e-4, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = float("inf"); patience = 0; hist = []; t0 = time.time()
    path = cache / "joint_tmr_best.pt"

    def loss_fn(pred, target):
        pj = pred.view(-1, 22, 3); tj = target.view(-1, 22, 3)
        return F.smooth_l1_loss(pj, tj) + 0.1 * (torch.linalg.vector_norm(pj - tj, dim=-1).mean() / 1000.0)

    for ep in range(1, args.epochs + 1):
        model.train(); s = 0.0; n = 0
        for f, p, t in trl:
            f, p, t = f.cuda(), p.cuda(), t.cuda()
            refined, _ = model(f, p)
            loss = loss_fn(refined, t)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            s += float(loss.detach()) * len(t); n += len(t)
        model.eval(); sv = 0.0; nv = 0
        with torch.no_grad():
            for f, p, t in val:
                f, p, t = f.cuda(), p.cuda(), t.cuda()
                refined, _ = model(f, p)
                sv += float(loss_fn(refined, t)) * len(t); nv += len(t)
        trlval, vv = s / n, sv / nv
        hist.append({"epoch": ep, "train": trlval, "val": vv})
        print(f"epoch {ep:03d} train={trlval:.5f} val={vv:.5f} t={time.time()-t0:.1f}s", flush=True)
        if vv < best:
            best = vv; patience = 0
            torch.save({"model": model.state_dict(), "args": vars(args), "best_val": best}, path)
        else:
            patience += 1
            if patience >= args.patience:
                print("early stopping", flush=True); break
    (cache / "joint_tmr_history.json").write_text(json.dumps(hist, indent=2))
    st = torch.load(path, map_location="cpu")
    model.load_state_dict(st["model"]); model.eval()
    err = []
    with torch.no_grad():
        for f, p, t in tel:
            refined, _ = model(f.cuda(), p.cuda())
            e = torch.linalg.vector_norm((refined.cpu() - t).view(-1, 22, 3), dim=-1)
            err.append(e)
    err = torch.cat(err, 0).numpy()
    res = {"samples": int(len(err)), "MJE_MPJPE_mm": float(err.mean()),
           "PCK50": float((err < 50).mean()), "PCK100": float((err < 100).mean()),
           "PCK150": float((err < 150).mean())}
    (cache / "hpe_tmr_eval.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
