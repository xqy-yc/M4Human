"""Evaluate direct HPE head on the test split (MPJPE and PCK)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tmr.hpe_head import JointHead
from tmr.train_tmr import stack_params


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", default=str(ROOT / "tmr_cache"))
    p.add_argument("--scale", default="p3"); p.add_argument("--split", default="s3")
    p.add_argument("--checkpoint", default=str(ROOT / "tmr_cache" / "hpe_head_best.pt"))
    p.add_argument("--batch-size", type=int, default=512)
    args = p.parse_args()
    torch.cuda.set_device(0)
    d = np.load(Path(args.cache_dir) / f"{args.scale}_{args.split}_test.npz")
    feat = torch.from_numpy(d["features"].astype(np.float32)); par = torch.from_numpy(stack_params(d))
    gt = d["gt_joints"] * 1000.0
    model = JointHead().cuda()
    st = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(st["model"] if "model" in st else st); model.eval()
    errs = []; preds = []
    with torch.no_grad():
        for i in range(0, len(feat), args.batch_size):
            pred = model(feat[i:i+args.batch_size].cuda(), par[i:i+args.batch_size].cuda()).cpu().numpy()
            preds.append(pred)
    pred = np.concatenate(preds, 0)
    err = np.linalg.norm(pred - gt, axis=-1)
    res = {
        "setting": {"scale": args.scale, "split": args.split, "samples": int(len(err))},
        "MJE_MPJPE_mm": float(err.mean()),
        "PCK50": float((err < 50).mean()), "PCK100": float((err < 100).mean()),
        "PCK150": float((err < 150).mean()),
        "per_joint_MPJPE_mm": err.mean(0).tolist(),
    }
    out = Path(args.cache_dir) / "hpe_eval.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2)); print("saved", out)


if __name__ == "__main__":
    main()
