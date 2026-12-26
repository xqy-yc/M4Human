"""Corruption robustness for the p3/s3 RT-Mesh, TMR, HPE head and TMR-J.

Evaluates the first N test frames under the same preset definitions used for
the earlier RT-Mesh robustness experiments.  The subset is small enough to run
on a single 4090; features are recomputed from the corrupted radar input.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dataset.m4human_dataset import RF3DPoseDataset
from dataset.m4human_utils import ToTensor
from main1_multigpu_clean import load_config
from mmwave_models.Tensor_models.RTmesh.tpn_mul_attn5 import Simple3DConvModelWithTripleCNNFPNAndAttention
from sources.Train_and_model_loss import compute_joints_from_vertices
from tmr.model import TemporalMotionRefiner
from tmr.hpe_head import JointHead
from tmr.train_tmr import build_windows


def make_corruption(name, seed=1234):
    if name == 'clean':
        return None
    gen = torch.Generator(device='cuda'); gen.manual_seed(seed)
    if name.startswith('frame_drop_'):
        n = int(name.split('_')[-1])
        def fn(x):
            B, T = x.shape[:2]
            idx = torch.topk(torch.rand((B, T), generator=gen, device=x.device), n, dim=1, largest=False).indices
            mask = torch.ones((B, T), device=x.device, dtype=x.dtype).scatter_(1, idx, 0.0)
            return x * mask.view(B, T, 1, 1, 1)
        return fn
    if name.startswith('noise_'):
        s = float(name.split('_')[-1])
        def fn(x):
            B = x.shape[0]
            noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
            scale = x.flatten(1).std(1).view(B, 1, 1, 1, 1).clamp_min(1e-6)
            return x + s * scale * noise
        return fn
    if name.startswith('voxel_mask_'):
        s = float(name.split('_')[-1])
        def fn(x):
            B, T, X, Y, Z = x.shape
            mask = torch.rand((B, 1, X, Y, Z), generator=gen, device=x.device) > s
            return x * mask.to(x.dtype)
        return fn
    raise ValueError(name)


def metrics_joints(joints, gt, thr=(50., 100., 150.)):
    e = torch.linalg.vector_norm(joints - gt, dim=-1)
    return float(e.mean()), [float((e < t).float().mean()) for t in thr]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=str(ROOT / 'config_baseline_p3.yaml'))
    p.add_argument('--checkpoint', default=str(ROOT / 'experiments/exp_20261225_190936/best_model_epoch0.pth'))
    p.add_argument('--cache-dir', default=str(ROOT / 'tmr_cache'))
    p.add_argument('--presets', default='clean,frame_drop_1,noise_0.1,voxel_mask_0.2')
    p.add_argument('--max-batches', type=int, default=128)
    p.add_argument('--out', default=str(ROOT / 'tmr_cache/robustness_p3.csv'))
    args = p.parse_args()
    cfg = load_config(args.config); torch.cuda.set_device(0)
    root = Path(args.cache_dir)
    smplx_dir = str((ROOT / 'models').resolve())
    ds = RF3DPoseDataset([], cache_dir=str((ROOT / 'm4human').resolve()), split='test',
        transform=transforms.Compose([ToTensor()]), load_save=True,
        main_modality=cfg['modality'], scale_id=cfg['scale'], split_id=cfg['split'],
        smplx_model_path=smplx_dir)
    loader = DataLoader(ds, batch_size=cfg['batch_size'], sampler=SequentialSampler(ds), num_workers=0, pin_memory=True)
    model = Simple3DConvModelWithTripleCNNFPNAndAttention(cfg['smplx_paths']).cuda()
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu')); model.eval()
    for p_ in model.parameters(): p_.requires_grad_(False)
    captured = {}
    h1 = model.fc1.register_forward_hook(lambda m,i,o: captured.__setitem__('fc1', o.detach()))
    h2 = model.fc1_m.register_forward_hook(lambda m,i,o: captured.__setitem__('fc1_m', o.detach()))
    tmr = TemporalMotionRefiner(window=8).cuda(); tmr.load_state_dict(torch.load(root/'tmr_best.pt', map_location='cpu')['model']); tmr.eval()
    head = JointHead().cuda(); head.load_state_dict(torch.load(root/'hpe_head_best.pt', map_location='cpu')['model']); head.eval()
    jtmr = TemporalMotionRefiner(param_dim=66, window=8).cuda(); jtmr.load_state_dict(torch.load(root/'joint_tmr_best.pt', map_location='cpu')['model']); jtmr.eval()
    # Collect GT for exactly the same first N samples.
    gt_joints, gt_vertices, indicators, gt_genders = [], [], [], []
    for bi, batch in enumerate(loader):
        if bi >= args.max_batches: break
        ind = batch['indicator']
        indicators.append(ind.numpy())
        gt_joints.append(batch['joints_root'].numpy())
        gt_vertices.append(batch['vertices'].numpy())
        gt_genders.append(batch['parameter']['gender'].numpy())
    gt_joints = np.concatenate(gt_joints, 0) * 1000.0
    indicators = np.concatenate(indicators, 0)
    gt_genders = np.concatenate(gt_genders, 0)
    N = len(gt_joints)
    windows = torch.from_numpy(build_windows(indicators, 8))
    print('subset', N, 'windows', tuple(windows.shape), flush=True)
    rows = []
    for preset in [x.strip() for x in args.presets.split(',') if x.strip()]:
        corrupt = make_corruption(preset)
        feats, preds, genders = [], [], []
        for bi, batch in enumerate(loader):
            if bi >= args.max_batches: break
            x = batch['rawImage_XYZ'].cuda(non_blocking=True)
            if corrupt is not None: x = corrupt(x)
            captured.clear()
            with torch.no_grad():
                out = model(x)
                f = (captured['fc1'] + captured['fc1_m']).detach().cpu()
            feats.append(f)
            preds.append([o.detach().cpu() for o in out]); genders.append(out[4].detach().cpu())
        feat = torch.cat(feats, 0); pred = [torch.cat([b[i] for b in preds], 0) for i in range(6)]
        pred_params = torch.cat([pred[0], pred[1], pred[2], pred[3]], dim=1)
        with torch.no_grad():
            # baseline HMR decode
            bv = []; bj = []
            for i in range(0, N, 32):
                v = model.get_smplx_output(pred[0][i:i+32].cuda(), pred[1][i:i+32].cuda(), pred[2][i:i+32].cuda(), pred[3][i:i+32].cuda(), pred[4][i:i+32].cuda())
                j = compute_joints_from_vertices(model, v, torch.from_numpy(gt_genders[i:i+32]).float().cuda())
                bv.append(v.detach().cpu()); bj.append(j.detach().cpu())
            bv = torch.cat(bv); bj = torch.cat(bj)
            # TMR decode (feature/param windows built from this subset)
            rp = []
            for i in range(0, N, 512):
                idx = windows[i:i+512]
                rf, _ = tmr(feat[idx].cuda(), pred_params[idx].cuda())
                rp.append(rf.cpu())
            rp = torch.cat(rp)
            tv = []; tj = []
            for i in range(0, N, 32):
                v = model.get_smplx_output(rp[i:i+32, :10].cuda(), rp[i:i+32, 10:73].cuda(), rp[i:i+32, 73:76].cuda(), rp[i:i+32, 76:79].cuda(), pred[4][i:i+32].cuda())
                j = compute_joints_from_vertices(model, v, torch.from_numpy(gt_genders[i:i+32]).float().cuda())
                tv.append(v.detach().cpu()); tj.append(j.detach().cpu())
            tv = torch.cat(tv); tj = torch.cat(tj)
            # HPE head and TMR-J
            hp = head(feat.cuda(), pred_params.cuda()).cpu()
            hp_flat = hp.reshape(N, -1)
            jp = []
            for i in range(0, N, 512):
                idx = windows[i:i+512]
                rf, _ = jtmr(feat[idx].cuda(), hp_flat[idx].cuda())
                jp.append(rf.cpu().view(-1, 22, 3))
            jp = torch.cat(jp)
        gtv = torch.from_numpy(np.concatenate(gt_vertices, 0)).float()
        gtj = torch.from_numpy(gt_joints).float()
        bve = torch.linalg.vector_norm(bv - gtv, dim=-1).mean().item()
        tve = torch.linalg.vector_norm(tv - gtv, dim=-1).mean().item()
        bje = torch.linalg.vector_norm(bj - gtj, dim=-1).mean().item()
        tje = torch.linalg.vector_norm(tj - gtj, dim=-1).mean().item()
        bm = metrics_joints(bj, gtj); tm = metrics_joints(tj, gtj); hm = metrics_joints(hp, gtj); jm = metrics_joints(jp, gtj)
        row = {'preset': preset, 'samples': N, 'baseline_MVE': bve, 'TMR_MVE': tve,
               'baseline_MPJPE': bm[0], 'TMR_MPJPE': tm[0], 'HPE_head_MPJPE': hm[0], 'TMRJ_MPJPE': jm[0],
               'baseline_PCK100': bm[1][1], 'TMR_PCK100': tm[1][1], 'HPE_head_PCK100': hm[1][1], 'TMRJ_PCK100': jm[1][1]}
        rows.append(row); print(row, flush=True)
    out = Path(args.out); out.parent.mkdir(exist_ok=True, parents=True)
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('saved', out)


if __name__ == '__main__':
    main()
