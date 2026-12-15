# (c) Mohammad Golbabaee 2024, University of Bristol
import copy
import json
from pathlib import Path
import time

import numpy as np
import scipy.io as sio
import torch

from flowqmap.denoiser import FMDenoiser
from flowqmap.dict_match import dict_match
from flowqmap.evaluate import evaluate_recon_compact_segnet_deli_v2 as eval
from flowqmap.evaluate import load_wm_gm_mask
from flowqmap.recon import MRF_pnptsmi_dm as recon_alg
from flowqmap.toep_nufft import NUFFT3D_toeplitz, get_sens_operator


def recon(param):
    args = copy.deepcopy(param)  # recon mutates args['recon_alg']
    with torch.no_grad():

        if args['recon_alg']['name'] != 'mrfpnpdm':
            raise ValueError(f"unrecognized recon_alg name: {args['recon_alg']['name']}")

        mr_signal = None

        if args['gdm']['type'] == 'dm':
            prox = {'dm': dict_match(args, device=args['device']).dm_apply}
        else:
            raise ValueError(f"unrecognized gdm type: {args['gdm']['type']}")

        if args['dn']['type'] == 'FM':
            prox['dn'] = FMDenoiser(args['dn'], device=args['device']).DNtsmi
        else:
            raise ValueError(f"unrecognized denoiser type {args['dn']['type']}")

        T = NUFFT3D_toeplitz(im_shape=args['dim']['tsmi_shape'],
                             path2toep_kernels=args['dir']['toeplitz_kernels'],
                             device=args['device'])

        AHy_file = args['dir']['AHy']
        AHy = torch.tensor(np.load(AHy_file)['AHy'], dtype=torch.complex64).unsqueeze(0)

        y_norms = np.load(AHy_file, allow_pickle=True)['y_norms'].item()
        AHy /= y_norms['sqrt_dcf_y_norm_2']

        if args['dir']['sens'] is not None:
            sens_file = args['dir']['sens']
            sens = torch.tensor(np.load(sens_file), dtype=torch.complex64).unsqueeze(0).to(args['device'])
            sens_op = get_sens_operator(sens)
        else:
            sens_op = None
            sens = None

        prox['f'] = lambda AHy, x_, opt: T.proxf(AHy.to(args['device']),
                                                 x_,
                                                 opt,
                                                 sens_op,
                                                 n_coils=args['dim']['ncoils'],
                                                 return_extra=True)

        out = {}
        args['recon_alg']['tsmi_shape'] = args['dim']['tsmi_shape']
        args['recon_alg']['device'] = args['device']
        args['recon_alg']['mr_signal'] = mr_signal
        args['recon_alg']['y_norms'] = y_norms

        torch.cuda.reset_peak_memory_stats(param['device'])
        torch.cuda.synchronize(param['device'])
        ttt = time.time()

        q_rec, xm_rec, _, val_scores = recon_alg(AHy, prox, args['recon_alg'])

        out['runtime'] = time.time() - ttt
        torch.cuda.synchronize(param['device'])
        out['GPU_Peak_Mem_MB'] = torch.cuda.max_memory_allocated(param['device']) / 1024 ** 2
        print('total runtime:', out['runtime'])

        q_rec = q_rec.reshape(-1, *args['dim']['tsmi_shape'][1:]).detach().cpu().numpy()
        xm_rec = xm_rec.reshape(*args['dim']['tsmi_shape']).detach().cpu().numpy()

        # un-normalise PD (channels 2:) and TSMI
        q_rec[2:] = q_rec[2:] * y_norms['sqrt_dcf_y_norm_2']
        xm_rec *= y_norms['sqrt_dcf_y_norm_2']

        q_rec = np.nan_to_num(q_rec, nan=0, posinf=0, neginf=0)
        xm_rec = np.nan_to_num(xm_rec, nan=0, posinf=0, neginf=0)

        recon_param = {**args['recon_alg'], 'device': 0, 'mr_signal': 0}
        out.update({
            'q_rec': q_rec, 'xm_rec': xm_rec,
            'stats_per_iter': val_scores,
            'recon_param': recon_param,
        })

        if ('gt' in args['dir']) and ('mask' in args['dir']):

            gt = sio.loadmat(args['dir']['gt'])
            q_ref = gt['out']['q_rec'][0, 0] if 'out' in gt else gt['q']
            xm_ref = gt['out']['xm_rec'][0, 0] if 'out' in gt else gt['xm']
            xm_ref[np.isnan(xm_ref)] = 0
            del gt

            mask_file = args['dir']['mask']
            if args['dataset'] == 'invivo':
                seg, mask_skullstrip, mask_wm, mask_gm = load_wm_gm_mask(q_ref, mask_file, data=args['dataset'])
            elif args['dataset'] == 'brainweb':
                seg, mask_skullstrip, mask_wm, mask_gm = load_wm_gm_mask(None, mask_file, data=args['dataset'])
            else:
                raise NotImplementedError

            param_eval = {'print_eval_metrics': True}
            out['stats'] = eval(q_rec.reshape((-1, *args['dim']['tsmi_shape'][1:])),
                                q_ref,
                                mask_skullstrip, param_eval, mr_signal=None,
                                xm=xm_rec, xm_ref=xm_ref, mask_wm=mask_wm, mask_gm=mask_gm)

            print('t1t2_mape (combined):', out['stats']['t1t2_mape'])

        if 'output' in args['dir'] and args['dir']['output'] is not None:
            save_path = Path(args['dir']['output'])
            if save_path.suffix == '.mat':
                save_dir = save_path.parent
                prefix = f'{save_path.stem}_'
            else:
                save_dir = save_path
                prefix = ''
            save_dir.mkdir(parents=True, exist_ok=True)

            if args.get('output_format', 1) >= 1:
                import nibabel as nib
                affine = np.eye(4)
                t1_map = q_rec[0]
                t2_map = q_rec[1]
                pd_map = np.abs(q_rec[2] + 1j * q_rec[3])

                nib.save(nib.Nifti1Image(t1_map.astype(np.float32), affine),
                         str(save_dir / f'{prefix}T1.nii.gz'))
                nib.save(nib.Nifti1Image(t2_map.astype(np.float32), affine),
                         str(save_dir / f'{prefix}T2.nii.gz'))
                nib.save(nib.Nifti1Image(pd_map.astype(np.float32), affine),
                         str(save_dir / f'{prefix}PD.nii.gz'))

                # save complex [5, D, H, W] as [D, H, W, 10] (real, imag)
                xm_10ch = np.concatenate([xm_rec.real, xm_rec.imag], axis=0)
                xm_nifti = xm_10ch.transpose(1, 2, 3, 0)
                nib.save(nib.Nifti1Image(xm_nifti.astype(np.float32), affine),
                         str(save_dir / f'{prefix}TSMI.nii.gz'))

                print(f'>> saved: {prefix}T1.nii.gz, {prefix}T2.nii.gz, '
                      f'{prefix}PD.nii.gz, {prefix}TSMI.nii.gz in {save_dir}')

            stats_out = {
                'runtime': out.get('runtime', 0),
                'GPU_Peak_Mem_MB': out.get('GPU_Peak_Mem_MB', 0),
            }
            if 'stats' in out:
                stats_out['eval'] = {k: float(v) if isinstance(v, (float, np.floating))
                                     else v for k, v in out['stats'].items()}
            sp = out.get('stats_per_iter')
            if sp is not None:
                def _coerce(v):
                    if isinstance(v, (list, tuple)):
                        return [float(x) for x in v]
                    if isinstance(v, (int, float, np.floating, np.integer)):
                        return float(v)
                    return str(v)
                stats_out['per_iter'] = {k: _coerce(v) for k, v in sp.items()}
            with open(save_dir / f'{prefix}stats.json', 'w') as f:
                json.dump(stats_out, f, indent=2, default=str)
            print(f'>> saved: {prefix}stats.json')

        del out, q_rec, xm_rec, sens_op, sens, args, T
        torch.cuda.empty_cache()
