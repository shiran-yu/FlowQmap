import time
import torch


def MRF_pnptsmi_dm(AHy, prox, args):
    """PnP-FM with in-loop Bloch dictionary matching; AHy is complex64 [1, C, H, W, D]."""

    with (torch.no_grad()):
        param = args.copy()
        param.setdefault('init', 'CG')
        param.setdefault('maxiter', 10)
        param.setdefault('cg_maxiter', 5)
        param.setdefault('cg_maxiter_init', 10)
        param.setdefault('cg_tol', 1e-5)
        param.setdefault('verbose', False)
        param.setdefault('gamma', 0.3)

        dim = param['tsmi_shape']
        sigma = torch.tensor(param['sigma_idx'].copy())  # flow-matching time t per iteration
        mu = torch.tensor(param['rho'].copy())  # denoiser penalty per iteration
        gamma = param['gamma'] * mu  # Bloch-constraint penalty
        AHy = AHy.clone().to(param['device'])

        proxf_param = {'cg_tol': param['cg_tol'], 'cg_maxiter': param['cg_maxiter_init']}

        if param['init'] in ('CG', 'CG-reg'):
            proxf_param['rho'] = 0 if param['init'] == 'CG' else (mu[0] + gamma[0])

            tpx = time.time()
            res = prox['f'](
                AHy,
                torch.zeros((1, *dim), device=param['device'], dtype=torch.complex64),
                proxf_param.copy()
            )
            tpx = time.time() - tpx

            xm = res['sol'].reshape(dim[0], -1)
            itpx = res['it']
            del res

        else:
            print("initialised from adjoint (gridding)")
            xm = AHy.clone().reshape(5, -1)
            itpx = 0
            tpx = 0

        q, z, _, _ = prox['dm'](xm=xm, xw=None, la=torch.zeros(3))  # z: Bloch-matched TSMI

        if param['maxiter'] == 0:
            return q, xm, _, None

        val_score = dict(tpx_init=tpx, tdn=[], tpx=[], tdm=[])
        v = torch.zeros_like(xm)  # ADMM dual variable for the Bloch constraint

        for i in range(0, param['maxiter']):

            tdn = time.time()
            xtilde = prox['dn'](xm, sigma=sigma[i], scaling=param['y_norms']['sqrt_dcf_y_norm_2'])
            tdn = time.time() - tdn

            x_target = (mu[i] * xtilde + gamma[i] * z - v) / (mu[i] + gamma[i])
            proxf_param.update({'rho': mu[i] + gamma[i], 'x0': xm.view(1, *dim), 'cg_maxiter': param['cg_maxiter']})

            tpx = time.time()
            res = prox['f'](AHy, x_target.view(1, *dim), proxf_param.copy())
            xm = res['sol'].squeeze(0).reshape(dim[0], -1)
            itpx = res['it']
            del res
            tpx = time.time() - tpx

            tdm = time.time()
            dm_in = xm + v / gamma[i] if gamma[i] != 0 else xm  # avoid 0/0 when gamma=0
            q, z, _, _ = prox['dm'](xm=dm_in, xw=None, la=torch.zeros(3))
            tdm = time.time() - tdm

            v = v + gamma[i] * (xm - z)

            val_score['tpx'].append(tpx)
            val_score['tdn'].append(tdn)
            val_score['tdm'].append(tdm)

            if param['verbose']:
                print(f'iter={i + 1} - runtimes: proxf {tpx:1.2e} - dn {tdn:1.2e} - dm {tdm:1.2e}')

        del v, z
        torch.cuda.empty_cache()

        return q, xm, _, val_score
