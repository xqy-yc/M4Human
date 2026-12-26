"""Evaluate the Temporal Motion Refiner on the full test split."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from main1_multigpu_clean import load_config
from mmwave_models.Tensor_models.RTmesh.tpn_mul_attn5 import (
    Simple3DConvModelWithTripleCNNFPNAndAttention,
)
from sources.Train_and_model_loss import compute_joints_from_vertices
from sources.evaluation_module_pc_multigpu import compute_average_joint_rotation_error
from tmr.model import TemporalMotionRefiner
from tmr.train_tmr import build_windows, stack_params, stack_targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config_baseline_p3.yaml"))
    parser.add_argument("--baseline-checkpoint",
                        default=str(ROOT / "experiments" / "exp_20261225_190936" / "best_model_epoch0.pth"))
    parser.add_argument("--tmr-checkpoint", default=str(ROOT / "tmr_cache" / "tmr_best.pt"))
    parser.add_argument("--cache-dir", default=str(ROOT / "tmr_cache"))
    parser.add_argument("--scale", default="p3")
    parser.add_argument("--split", default="s3")
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--baseline-mode", action="store_true",
                        help="evaluate cached baseline parameters instead of TMR")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = np.load(Path(args.cache_dir) / f"{args.scale}_{args.split}_test.npz")
    features = data["features"].astype(np.float32)
    params = stack_params(data)
    targets = stack_targets(data)
    windows = build_windows(data["indicator"], args.window)
    n = len(features)

    torch.cuda.set_device(0)
    # Baseline model is only used to decode refined SMPL-X parameters.
    baseline = Simple3DConvModelWithTripleCNNFPNAndAttention(cfg["smplx_paths"]).cuda()
    baseline.load_state_dict(torch.load(args.baseline_checkpoint, map_location="cpu"))
    baseline.eval()
    for p in baseline.parameters():
        p.requires_grad_(False)

    tmr = None
    if not args.baseline_mode:
        tmr = TemporalMotionRefiner(window=args.window).cuda()
        state = torch.load(args.tmr_checkpoint, map_location="cpu")
        tmr.load_state_dict(state["model"] if "model" in state else state)
        tmr.eval()

    thresholds = (50.0, 100.0, 150.0)
    sums = {"vertex": 0.0, "jloc": 0.0, "jrot": 0.0, "mloc": 0.0, "gacc": 0.0}
    pck_sums = [0.0, 0.0, 0.0]
    total = 0

    feat_t = torch.from_numpy(np.ascontiguousarray(features))
    par_t = torch.from_numpy(np.ascontiguousarray(params))
    win_t = torch.from_numpy(windows)

    with torch.no_grad():
        for start in range(0, n, args.batch_size):
            end = min(start + args.batch_size, n)
            idx = win_t[start:end]
            if args.baseline_mode:
                r = torch.from_numpy(params[start:end]).float().cuda()
            else:
                feat = feat_t[idx].cuda()
                par = par_t[idx].cuda()
                refined, _ = tmr(feat, par)
                r = refined.detach()
            pred_betas = r[:, :10]
            pred_pose = r[:, 10:73]
            pred_root = r[:, 73:76]
            pred_trans = r[:, 76:79]
            pred_gender = torch.from_numpy(data["pred_gender"][start:end]).float().cuda()

            gt_betas = torch.from_numpy(data["gt_betas"][start:end]).float().cuda()
            gt_pose = torch.from_numpy(data["gt_pose_body"][start:end]).float().cuda()
            gt_root = torch.from_numpy(data["gt_root_orient"][start:end]).float().cuda()
            gt_trans = torch.from_numpy(data["gt_trans"][start:end]).float().cuda()
            gt_gender = torch.from_numpy(data["gt_gender"][start:end]).float().cuda()

            pred_vertices = baseline.get_smplx_output(
                pred_betas, pred_pose, pred_root, pred_trans, pred_gender
            )
            gt_vertices = baseline.get_smplx_output(
                gt_betas, gt_pose, gt_root, gt_trans, gt_gender
            )
            pred_joints = compute_joints_from_vertices(baseline, pred_vertices, gt_gender)
            gt_joints = compute_joints_from_vertices(baseline, gt_vertices, gt_gender)

            v_err = torch.norm(pred_vertices - gt_vertices, dim=-1).mean(-1)
            j_err = torch.norm(pred_joints - gt_joints, dim=-1)
            sums["vertex"] += float(v_err.sum())
            sums["jloc"] += float(j_err.mean(-1).sum())
            sums["jrot"] += float(compute_average_joint_rotation_error(pred_pose, gt_pose).sum())
            sums["mloc"] += float((torch.norm(pred_trans - gt_trans, dim=-1) * 1000).sum())
            sums["gacc"] += float((pred_gender > 0.5).eq(gt_gender).float().sum())
            for k, t in enumerate(thresholds):
                pck_sums[k] += float((j_err < t).float().mean(-1).sum())
            total += end - start
            if start % (args.batch_size * 20) == 0:
                print(f"evaluated {end}/{n}", flush=True)

    result = {
        "setting": {"scale": args.scale, "split": args.split, "window": args.window, "samples": total},
        "MVE_mm": sums["vertex"] / total,
        "MJE_MPJPE_mm": sums["jloc"] / total,
        "MRE_deg": sums["jrot"] / total,
        "TE_mm": sums["mloc"] / total,
        "Gender_Acc": sums["gacc"] / total,
        "PCK50": pck_sums[0] / total,
        "PCK100": pck_sums[1] / total,
        "PCK150": pck_sums[2] / total,
    }
    if args.out:
        out = Path(args.out)
    else:
        out = Path(args.cache_dir) / ("baseline_eval.json" if args.baseline_mode else "tmr_eval.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
