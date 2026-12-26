"""Precompute frozen RT-Mesh features and per-frame predictions for TMR.

The cache contains, for every frame of a split:
  features        (N, 1024)  fused detection+mesh feature
  pred_*          baseline predictions
  gt_*            ground-truth SMPL-X parameters and 22 joints
  indicator       (N, 3)     [subject, action, frame]

Run from the repository root:
    python tmr/precompute_features.py --splits train,val,test
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dataset.m4human_dataset import RF3DPoseDataset
from dataset.m4human_utils import ToTensor
from main1_multigpu_clean import load_config
from mmwave_models.Tensor_models.RTmesh.tpn_mul_attn5 import (
    Simple3DConvModelWithTripleCNNFPNAndAttention,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config_baseline_p3.yaml"))
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "experiments" / "exp_20261225_190936" / "best_model_epoch0.pth"),
    )
    parser.add_argument("--out-dir", default=str(ROOT / "tmr_cache"))
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-batches", type=int, default=0,
                        help="optional limit for a quick pilot; 0 = full split")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    smplx_dir = os.path.dirname(os.path.dirname(cfg["smplx_paths"]["neutral"]))

    torch.cuda.set_device(0)
    model = Simple3DConvModelWithTripleCNNFPNAndAttention(cfg["smplx_paths"]).cuda()
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded baseline: {args.checkpoint}")

    captured = {}
    hooks = [
        model.fc1.register_forward_hook(
            lambda m, i, o: captured.__setitem__("fc1", o.detach())
        ),
        model.fc1_m.register_forward_hook(
            lambda m, i, o: captured.__setitem__("fc1_m", o.detach())
        ),
    ]

    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        out_path = out_dir / f"{cfg['scale']}_{cfg['split']}_{split}.npz"
        if out_path.exists():
            print(f"skip existing {out_path}")
            continue
        ds = RF3DPoseDataset(
            [],
            cache_dir=cfg["cached_root"],
            split=split,
            transform=transforms.Compose([ToTensor()]),
            load_save=True,
            main_modality=cfg["modality"],
            scale_id=cfg["scale"],
            split_id=cfg["split"],
            smplx_model_path=smplx_dir,
        )
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        keys = [
            "features", "indicator",
            "pred_betas", "pred_pose_body", "pred_root_orient", "pred_trans", "pred_gender",
            "gt_betas", "gt_pose_body", "gt_root_orient", "gt_trans", "gt_gender", "gt_joints",
        ]
        store = {k: [] for k in keys}
        t0 = time.time()
        with torch.no_grad():
            for b_idx, batch in enumerate(loader):
                if args.max_batches and b_idx >= args.max_batches:
                    break
                x = batch["rawImage_XYZ"].cuda(non_blocking=True)
                captured.clear()
                pred_betas, pred_pose, pred_root, pred_trans, pred_gender, _ = model(x)
                feature = (captured["fc1"] + captured["fc1_m"]).detach().cpu().numpy()
                store["features"].append(feature.astype(np.float32))
                store["indicator"].append(batch["indicator"].cpu().numpy())
                store["pred_betas"].append(pred_betas.detach().cpu().numpy())
                store["pred_pose_body"].append(pred_pose.detach().cpu().numpy())
                store["pred_root_orient"].append(pred_root.detach().cpu().numpy())
                store["pred_trans"].append(pred_trans.detach().cpu().numpy())
                store["pred_gender"].append(pred_gender.detach().cpu().numpy())
                gt = batch["parameter"]
                store["gt_betas"].append(gt["betas"].detach().cpu().numpy())
                store["gt_pose_body"].append(gt["pose_body"].detach().cpu().numpy())
                store["gt_root_orient"].append(gt["root_orient"].detach().cpu().numpy())
                store["gt_trans"].append(gt["trans"].detach().cpu().numpy())
                store["gt_gender"].append(gt["gender"].detach().cpu().numpy())
                store["gt_joints"].append(batch["joints_root"].cpu().numpy())
                if b_idx % 200 == 0:
                    print(f"  {split}: {b_idx}/{len(loader)} batches, {time.time()-t0:.1f}s", flush=True)
        arrays = {k: np.concatenate(v, axis=0) for k, v in store.items()}
        np.savez(out_path, **arrays)
        print(f"saved {out_path}: N={len(arrays['indicator'])}, {time.time()-t0:.1f}s")

    for h in hooks:
        h.remove()


if __name__ == "__main__":
    main()
