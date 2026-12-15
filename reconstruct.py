#!/usr/bin/env python
"""Command-line inference entry point for FlowQmap."""
import argparse
import copy
import json
import os
from pathlib import Path

os.environ.setdefault('PYTHONUNBUFFERED', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import numpy as np


ALL_SUBJECTS = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]  # subject 1 is excluded
DEFAULT_LAMBDA_FILE = 'results/table1_flowqmap.json'

# FlowQmap operating point (reproduces Table 1).
OPERATING_POINT = {
    'device': 'cuda:0',
    'dataset': 'invivo',
    'seed': 42,
    'output_format': 1,  # save NIfTI maps and stats.json
    'dim': {
        'tsmi_shape': [5, 256, 256, 256],  # [svd_channels, D, H, W]
        'NTimepoints': 500,
        'ncoils': 10,
    },
    'dn': {
        'type': 'FM',
        'use_amp': True,
        'image_npixels': [256, 256, 256],
        'patch_size': 64,
        'batch_size': 4,
        'use_stride': False,  # non-overlapping patches
        'use_roll': True,  # random spatial shift per iteration
        'input_normalise': 'global_norm',
        'global_scale': 0.0073,
        'mc_K': 10,  # Monte Carlo draws per denoising step
    },
    'gdm': {
        'type': 'dm',  # exact dictionary matching
        'nbatch': 256,  # number of voxel blocks
    },
    'recon_alg': {
        'name': 'mrfpnpdm',  # PnP-FM with in-loop dictionary matching
        'maxiter': 10,
        't_start': 0.5,
        't_end': 0.99,
        'law': 'corrected',
        'gamma': 0.3,  # relative Bloch weight: gamma_k = gamma * mu_k
        'init': 'CG',
        'cg_maxiter_init': 10,
        'cg_maxiter': 5,
        'cg_tol': 1e-5,
    },
}


def set_rng(torch_module, seed=42):
    torch_module.manual_seed(seed)
    torch_module.cuda.manual_seed(seed)
    torch_module.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch_module.backends.cudnn.deterministic = True
    torch_module.backends.cudnn.benchmark = False


def penalty(t, lam, law='corrected'):
    if law == 'corrected':
        return lam * t ** 2 / (1 - t) ** 2
    raise ValueError(f'Unsupported penalty law: {law}')


def data_dirs(data_root, R, n):
    root = str(data_root).rstrip('/') + '/'
    subj = f'subject{n:02d}'
    return {
        'toeplitz_kernels': f'{root}R{R}/toeplitz/',
        'dict': f'{root}dictionary.mat',
        'AHy': f'{root}R{R}/{subj}/AHy.npz',
        'sens': f'{root}R{R}/{subj}/sense.npy',
        'mask': f'{root}segmentation/{subj}.mat',
        'gt': f'{root}reference/{subj}.mat',
    }


def load_lambdas(lambda_file):
    path = Path(lambda_file)
    if not path.exists() and lambda_file == DEFAULT_LAMBDA_FILE:
        fallback = Path(__file__).resolve().parent / DEFAULT_LAMBDA_FILE
        if fallback.exists():
            path = fallback
    data = json.loads(path.read_text())
    return {arm['name']: arm['per_fold'] for arm in data['arms']}


def relative_denoiser_path(weights_dir, filename):
    path = Path(weights_dir) / filename
    return filename if path.is_absolute() else path.as_posix()


def settings_record(args, R, n, lam, law, rel_denoiser_path):
    algorithm, denoiser = args['recon_alg'], args['dn']
    return {
        'R': str(R),
        'subject': int(n),
        'lambda': float(lam),
        'law': law,
        'name': algorithm['name'],
        'maxiter': algorithm['maxiter'],
        'sigma_idx': np.asarray(algorithm['sigma_idx'], dtype=float).tolist(),
        'mc_K': denoiser['mc_K'],
        'use_roll': denoiser['use_roll'],
        'use_stride': denoiser['use_stride'],
        'denoiser_path': rel_denoiser_path,
        'rho': np.asarray(algorithm['rho'], dtype=float).tolist(),
        'gamma': algorithm['gamma'],
        'cg_maxiter': algorithm['cg_maxiter'],
    }


def build_recon_args(R, n, lam, weights_dir, data_root, subj_out_dir):
    args = copy.deepcopy(OPERATING_POINT)
    args.pop('seed')
    alg = args['recon_alg']
    t_start = alg.pop('t_start')
    t_end = alg.pop('t_end')
    law = alg.pop('law')
    t = np.linspace(t_start, t_end, alg['maxiter'])
    alg['sigma_idx'] = t
    alg['rho'] = penalty(t, lam, law)

    weights_name = f'flowqmap_fold{n:02d}.safetensors'
    args['dn']['denoiser_path'] = str(Path(weights_dir) / weights_name)
    args['dir'] = {**data_dirs(data_root, R, n), 'output': str(subj_out_dir)}

    rel_weights = relative_denoiser_path(weights_dir, weights_name)
    settings = settings_record(args, R, n, lam, law, rel_weights)
    return args, settings


def parse_subjects(tokens, parser):
    raw = [part.strip() for tok in tokens for part in tok.split(',') if part.strip()]
    if any(tok.lower() == 'all' for tok in raw):
        return list(ALL_SUBJECTS)
    subjects = []
    for tok in raw:
        try:
            subj = int(tok)
        except ValueError:
            parser.error(f'Invalid subject {tok!r}; pass integers from {ALL_SUBJECTS} or "all".')
        if subj == 1:
            parser.error(f'Subject 1 is never evaluated; valid subjects are {ALL_SUBJECTS}.')
        if subj not in ALL_SUBJECTS:
            parser.error(f'Invalid subject {subj}; valid subjects are {ALL_SUBJECTS}.')
        if subj not in subjects:
            subjects.append(subj)
    if not subjects:
        parser.error('No subjects specified.')
    return subjects


def build_parser():
    parser = argparse.ArgumentParser(description='Run FlowQmap 3D MRF reconstruction.')
    parser.add_argument('--R', nargs='+', choices=['8', '4'], default=['8', '4'],
                        help='Acceleration factor(s) R to reconstruct (8 and/or 4).')
    parser.add_argument('--subjects', nargs='+', default=['all'],
                        help='Subject indices (from 0 2 3 4 5 6 7 8 9 10 11) or "all".')
    parser.add_argument('--weights_dir', required=True,
                        help='Directory containing flowqmap_fold{n:02d}.safetensors weights.')
    parser.add_argument('--data_root', required=True,
                        help='Root directory of the FlowQmap data (scripts/fetch_data.sh).')
    parser.add_argument('--output_dir', required=True,
                        help='Directory to write per-subject outputs and summary.json.')
    parser.add_argument('--lambda_file', default=DEFAULT_LAMBDA_FILE,
                        help='JSON file with the lambda of each subject.')
    parser.add_argument('--dry_run', action='store_true',
                        help='Write settings.json and summary.json without loading data or weights.')
    return parser


def main():
    parser = build_parser()
    cli = parser.parse_args()
    Rs = list(dict.fromkeys(cli.R))
    subjects = parse_subjects(cli.subjects, parser)
    lambdas = load_lambdas(cli.lambda_file)

    torch_module = None
    recon_fn = None
    if not cli.dry_run:
        import torch as torch_module
        from flowqmap.experiment import recon as recon_fn

        if not torch_module.cuda.is_available():
            raise SystemExit('ERROR: no CUDA GPU visible.')

    out_root = Path(cli.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    summary = {'dry_run': True} if cli.dry_run else {}
    per_subject = {}

    for R in Rs:
        arm_name = f'R{R}_nested'
        if arm_name not in lambdas:
            raise KeyError(f'Arm {arm_name!r} not found in {cli.lambda_file}')
        per_r = {}
        t1_vals, t2_vals, cd_vals = [], [], []

        for n in subjects:
            fold_key = f'vol{n}'
            if fold_key not in lambdas[arm_name]:
                raise KeyError(f'Fold {fold_key!r} not found under {arm_name!r} in {cli.lambda_file}')
            lam = float(lambdas[arm_name][fold_key]['lambda'])

            subj_out_dir = out_root / f'R{R}' / fold_key
            subj_out_dir.mkdir(parents=True, exist_ok=True)
            recon_args, settings = build_recon_args(
                R, n, lam, cli.weights_dir, cli.data_root, subj_out_dir
            )
            (subj_out_dir / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')

            if cli.dry_run:
                per_r[fold_key] = {}
                continue

            set_rng(torch_module, OPERATING_POINT['seed'])
            recon_fn(recon_args)

            stats = json.loads((subj_out_dir / 'stats.json').read_text())
            ev = stats['eval']
            t1_mape = float(ev['t1_mape'])
            t2_mape = float(ev['t2_mape'])
            cd = float(ev['xm_cos_dist'])
            per_r[fold_key] = {'t1_mape': t1_mape, 't2_mape': t2_mape, 'cd': cd}
            t1_vals.append(t1_mape)
            t2_vals.append(t2_mape)
            cd_vals.append(cd)

        per_subject[f'R{R}'] = per_r
        if cli.dry_run:
            summary[f'R{R}_n'] = len(subjects)
        else:
            summary[f'R{R}_t1_mape'] = float(np.mean(t1_vals))
            summary[f'R{R}_t2_mape'] = float(np.mean(t2_vals))
            summary[f'R{R}_cd'] = float(np.mean(cd_vals))
            summary[f'R{R}_n'] = len(t1_vals)

    summary['per_subject'] = per_subject
    (out_root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if not cli.dry_run:
        for R in Rs:
            print(f"T1 MAPE R={R} (%) {100 * summary[f'R{R}_t1_mape']:.4g}, "
                  f"T2 MAPE R={R} (%) {100 * summary[f'R{R}_t2_mape']:.4g}, "
                  f"TSMI CD R={R} (1e-3) {1000 * summary[f'R{R}_cd']:.4g}")


if __name__ == '__main__':
    main()
