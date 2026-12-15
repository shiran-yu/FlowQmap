import torch
from monai.transforms import CenterSpatialCrop, DivisiblePad
from safetensors.torch import load_file

from flowqmap.norm import GLOBAL_SCALE
from flowqmap.unet.unet import UNetModel


# image: [B, C, D, H, W]
def patch_3d(image, patch_size=(64, 64, 64), stride=(16, 16, 16)):
    patches = image.unfold(2, patch_size[0], stride[0]).unfold(3, patch_size[1], stride[1]).unfold(4, patch_size[2], stride[2])
    patches = patches.permute(0, 2, 3, 4, 1, 5, 6, 7).contiguous()
    patches = patches.view(-1, image.size(1), patch_size[0], patch_size[1], patch_size[2])
    return patches


def unptach_3d(patches, image_shape, patch_size=(64, 64, 64), stride=(16, 16, 16)):
    B, C, D, H, W = image_shape
    D_p, H_p, W_p = patch_size

    reconstructed = torch.zeros(B, C, D, H, W, device=patches.device, dtype=patches.dtype)
    norm_map = torch.zeros(B, C, D, H, W, device=patches.device, dtype=patches.dtype)

    patches = patches.view(B, -1, C, D_p, H_p, W_p)

    patch_idx = 0
    for d in range(0, D - D_p + 1, stride[0]):
        for h in range(0, H - H_p + 1, stride[1]):
            for w in range(0, W - W_p + 1, stride[2]):
                reconstructed[:, :, d:d + D_p, h:h + H_p, w:w + W_p] += patches[:, patch_idx]
                norm_map[:, :, d:d + D_p, h:h + H_p, w:w + W_p] += 1
                patch_idx += 1

    reconstructed /= norm_map
    return reconstructed


def idx2batch(data, batch_size=500):
    return [data[i:i + batch_size] for i in range(0, len(data), batch_size)]


class FMDenoiser:
    def __init__(self, param, device):
        self.image_npixels = param['image_npixels']
        self.denoiser_path = param['denoiser_path']
        self.patch_sz = param.get('patch_size', 64)
        self.batch_sz = param.get('batch_size', 4)
        self.use_amp = param.get('use_amp', False)
        use_stride = param.get('use_stride', False)
        self.device = device
        self.dn_type = param['type']

        if isinstance(use_stride, bool):
            if use_stride:
                self.stride_sz = self.patch_sz // 2
            else:
                self.stride_sz = self.patch_sz
        elif isinstance(use_stride, int):
            if use_stride <= 0:
                raise ValueError("use_stride integer must be > 0")
            self.stride_sz = self.patch_sz // use_stride
        else:
            raise TypeError("use_stride must be False, True, or a positive integer")

        if self.dn_type == 'FM':
            if param.get('input_normalise', 'global_norm') != 'global_norm':
                raise ValueError("Only global_norm input normalisation is supported")
            global_scale = float(param.get('global_scale', GLOBAL_SCALE))
            self.channel_scales = torch.full((10, 1, 1, 1), global_scale, dtype=torch.float32, device=device)

            self.mc_K = int(param.get('mc_K', 10))  # Monte Carlo draws per step
            self.use_roll = param.get('use_roll', True)
            model_channels = 64
            channel_mult = (1, 2, 4, 8, 8)
            atten_res = (4, 8)
        else:
            raise ValueError('unrecognised DN type')

        print('loading denoiser ' + self.denoiser_path)
        self.models = UNetModel(dims=3,
                                image_size=self.patch_sz,
                                in_channels=10,
                                out_channels=10,
                                model_channels=model_channels,
                                channel_mult=channel_mult,
                                num_res_blocks=2,
                                attention_resolutions=atten_res,
                                num_heads=4,
                                num_heads_upsample=-1,
                                num_head_channels=-1,
                                dropout=0.0,
                                use_checkpoint=False,
                                use_scale_shift_norm=True,
                                resblock_updown=False,
                                use_fp16=self.use_amp,
                                use_new_attention_order=False,
                                ).to('cpu').eval()

        self.models.load_state_dict(load_file(self.denoiser_path), strict=True)
        self.models.to(self.device).eval()

        for _, v in self.models.named_parameters():
            v.requires_grad = False

    def DNtsmi(self, x, sigma, scaling=None):
        """Denoise complex TSMI [C, H*W*D] at flow time sigma in (0, 1)."""
        with torch.no_grad():
            x = torch.concatenate((torch.real(x), torch.imag(x)), dim=0)
            x = x.view(-1, *self.image_npixels).to(self.device)
            im_shape = x.shape

            # rescale to training units
            a = scaling
            x = x * float(a) / self.channel_scales

            x = DivisiblePad(k=self.stride_sz, mode='constant', method='symmetric')(x)

            if self.use_roll:
                shifts = torch.randint(-int(self.patch_sz / 2), int(self.patch_sz / 2), (3,))
            else:
                shifts = torch.zeros(3, dtype=torch.long)
            x = torch.roll(x, shifts=tuple(shifts.tolist()), dims=(1, 2, 3))

            x_shape = (x.unsqueeze(0)).shape

            patches = patch_3d(x.unsqueeze(0),
                               patch_size=(self.patch_sz,) * 3,
                               stride=(self.stride_sz,) * 3)

            b = idx2batch(range(patches.shape[0]), self.batch_sz)

            t = float(sigma.item()) if torch.is_tensor(sigma) else float(sigma)

            te_full = torch.full((self.batch_sz,), t * 1000.0,
                                 device=self.device, dtype=torch.float32)
            K = getattr(self, 'mc_K', 10)

            x_clean_acc = torch.zeros_like(patches)
            if self.use_amp:
                with torch.amp.autocast("cuda"):
                    for j in range(len(b)):
                        te = te_full[:len(b[j])]
                        x0 = patches[b[j]].clone()
                        x_acc = torch.zeros_like(x0)
                        for _ in range(K):
                            pert = t * x0 + (1.0 - t) * torch.randn_like(x0)
                            v_k = self.models(pert, te).to(x0.dtype)
                            x_acc += pert + (1.0 - t) * v_k
                        x_clean_acc[b[j]] = x_acc / K
            else:
                for j in range(len(b)):
                    te = te_full[:len(b[j])]
                    x0 = patches[b[j]].clone()
                    x_acc = torch.zeros_like(x0)
                    for _ in range(K):
                        pert = t * x0 + (1.0 - t) * torch.randn_like(x0)
                        v_k = self.models(pert, te)
                        x_acc += pert + (1.0 - t) * v_k
                    x_clean_acc[b[j]] = x_acc / K

            x_clean = x_clean_acc

            x = unptach_3d(x_clean, image_shape=x_shape,
                           patch_size=(self.patch_sz, self.patch_sz, self.patch_sz),
                           stride=(self.stride_sz, self.stride_sz, self.stride_sz)).squeeze(0)
            del patches, x_clean

            x = torch.roll(x, shifts=tuple((-shifts).tolist()), dims=(1, 2, 3))

            x = CenterSpatialCrop(roi_size=tuple(im_shape[1:]))(x)

            # rescale back to input units
            x = x * self.channel_scales / float(a)

            x = x.reshape(im_shape[0], -1)
            x = x[:5] + 1j * x[5:]
            return x
