# (c) Mohammad Golbabaee 2024, University of Bristol
import torch
import numpy as np


class NUFFT3D_toeplitz:
    def __init__(self, im_shape, path2toep_kernels, device, dtype=torch.complex64):
        self.path2toep_kernels = path2toep_kernels
        self.im_shape = im_shape
        self.device = device
        self.dtype = dtype
        self.inds, self.Kernels = self.load_toepkernels2torch()
        self.Kernels = self.Kernels.real.to(device)  # real because the SVD basis is real
        print('Toeplitz nufft kernels loaded.')

    def forward_gpu(self, x, sens_op, n_coils):
        """Approximate A^H dcf A(x) via Toeplitz FFT for x [B, C, H, W, D]."""
        with torch.no_grad():

            [batch_size, ch_svd, H, W, D] = x.shape
            X_out = torch.zeros_like(x)

            if sens_op is not None:
                for c in range(n_coils):
                    X = sens_op(x, mode='forward', coil_idx=c)
                    X = torch.fft.fftn(X, s=(2*H, 2 * W, 2 * D), norm="ortho")


                    X = ((X[:, 0].unsqueeze(1) * self.Kernels[:, self.inds[0]]) + (
                                X[:, 1].unsqueeze(1) * self.Kernels[:, self.inds[1]]) +
                         (X[:, 2].unsqueeze(1) * self.Kernels[:, self.inds[2]]) + (
                                     X[:, 3].unsqueeze(1) * self.Kernels[:, self.inds[3]]) +
                         (X[:, 4].unsqueeze(1) * self.Kernels[:, self.inds[4]]))

                    X_out += sens_op(torch.fft.ifftn(X, dim=(-3, -2, -1), norm="ortho")[..., :H, :W, :D],
                                     mode='adjoint', coil_idx=c)
                del X, x


            else:
                x = torch.fft.fftn(x, s=(2 * H, 2 * W, 2 * D), norm="ortho")
                x = ((x[:, 0].unsqueeze(1) * self.Kernels[:, self.inds[0]]) + (
                            x[:, 1].unsqueeze(1) * self.Kernels[:, self.inds[1]]) +
                     (x[:, 2].unsqueeze(1) * self.Kernels[:, self.inds[2]]) + (
                                 x[:, 3].unsqueeze(1) * self.Kernels[:, self.inds[3]]) +
                     (x[:, 4].unsqueeze(1) * self.Kernels[:, self.inds[4]]))
                X_out = torch.fft.ifftn(x, dim=(-3, -2, -1), norm="ortho")[..., :H, :W, :D]
                del x

            return X_out


    def load_toepkernels2torch(self):
        ch_svd, H, W, D = self.im_shape
        num_ker = int(ch_svd * (ch_svd + 1) / 2)

        # 15 upper-triangular kernels of the symmetric 5x5 Toeplitz operator
        Kernels = torch.zeros((num_ker, 2 * H, 2 * W, 2 * D), dtype=self.dtype)

        for i in range(num_ker):
            Kernels[i] = torch.tensor(np.load(self.path2toep_kernels + "toeplitz_kernel_" + str(i + 1) + ".npy"),
                                      dtype=self.dtype)
            inds = [[1, 2, 3, 4, 5, ],
                    [2, 6, 7, 8, 9, ],
                    [3, 7, 10, 11, 12, ],
                    [4, 8, 11, 13, 14, ],
                    [5, 9, 12, 14, 15]]
            inds = np.array(inds) - 1

        return inds, Kernels.unsqueeze(0)  # [1, num_ker, 2H, 2W, 2D]

    def proxf(self, AHy, x, opt, sens_op, n_coils=8, return_extra=False):
        if 'x0' not in opt:
            opt['x0'] = AHy.clone()
        if 'lambd' not in opt:
            opt['lambd'] = 0  # optional Tikhonov weight
        return mybasic_cg(mv=lambda u: (opt['rho'] + opt['lambd']) * u + self.forward_gpu(u, sens_op, n_coils),
                              r=AHy + opt['rho'] * x,
                              x0 = opt['x0'].clone(),
                              maxiter= opt['cg_maxiter'], tol= opt['cg_tol'], verbose=False, return_extra=return_extra)

def get_sens_operator(sens):
    # sens: [B, ncoils, H, W, D]
    def apply(x, mode, coil_idx='all'):
        if coil_idx == 'all' and mode == 'forward':
            # x: [B, ch_svd, H, W, D]
            return x.unsqueeze(2) * sens.unsqueeze(1)
        elif coil_idx == 'all' and mode == 'adjoint':
            return (x * sens.conj()).sum(1)
        elif coil_idx != 'all' and mode == 'forward':
            return x * sens[:, coil_idx].unsqueeze(1)
        elif coil_idx != 'all' and mode == 'adjoint':
            return x * sens[:, coil_idx].conj().unsqueeze(1)

    return apply

def mybasic_cg(mv, r, x0, maxiter, tol, verbose=False, return_extra= False):
    """Solve M x = r for PSD operator mv(x) = M x by conjugate gradient."""
    with torch.no_grad():
        bnorm = torch.linalg.norm(r)
        rtol = bnorm *tol

        r.sub_(mv(x0))
        p = r.clone()
        rnorm_old = torch.linalg.norm(r)**2
        rnorm = rnorm_old
        k = -1

        if torch.sqrt(rnorm_old) < rtol:
            k=-1
        else:

            for k in range(maxiter):
                Ap = mv(p)
                alpha = rnorm_old/(p.conj()*Ap).sum()
                x0.add_(alpha * p)
                r.sub_(alpha*Ap)
                del Ap
                rnorm = torch.linalg.norm(r)**2
                if verbose:
                    print(f'cg-iter {k}: abs_residual {rnorm:.4e}, rel_residual {torch.sqrt(rnorm)/bnorm:.4e}')
                if torch.sqrt(rnorm) < rtol:
                    break
                beta = rnorm/rnorm_old
                p.add_(r, alpha=1/beta).mul_(beta)  # p = r + beta * p
                rnorm_old = rnorm

        if verbose:
            print(f'cg terminates: iter {k+1}, rel_residual {torch.sqrt(rnorm) / bnorm:.3e}.')
        if return_extra:
            return {'sol': x0,'it': k+1, 'rel_residual': (torch.sqrt(rnorm) / bnorm).item()}
        else:
            return x0
