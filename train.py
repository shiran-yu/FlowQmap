#!/usr/bin/env python3
"""Train one leave-one-subject-out fold of the 3D FlowQmap prior."""

import argparse
import time
from pathlib import Path

import torch
from accelerate import Accelerator
from flow_matching.path import AffineProbPath
from flow_matching.path import scheduler as fm_scheduler
from monai.data import set_track_meta
from monai.transforms import (
    CenterSpatialCrop,
    Compose,
    RandScaleIntensity,
    RandSpatialCrop,
)
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from flowqmap.config import Config
from flowqmap.data import Dataset_TGAS_tsmi_clean as Dataset
from flowqmap.norm import GLOBAL_SCALE
from flowqmap.unet.unet import UNetModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one leave-one-subject-out fold of the 3D FlowQmap prior."
    )
    parser.add_argument(
        "--test_subject",
        type=int,
        required=True,
        choices=[0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        metavar="{0,2..11}",
        help="Held-out subject index (0, 2-11) for leave-one-subject-out training; subject 1 is not used.",
    )
    parser.add_argument(
        "--data_root",
        type=Path,
        required=True,
        help="Root data directory holding reference/subjectNN.mat reference TSMI volumes.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Output directory: periodic checkpoints in {output_dir}/fold{NN}/, the final weights as "
        "{output_dir}/flowqmap_fold{NN}.safetensors, the file reconstruct.py --weights_dir loads.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "configs" / "train.json",
        help="Path to training config JSON (default: configs/train.json).",
    )
    return parser.parse_args()


def _global_norm(x):
    return x / GLOBAL_SCALE


def _save_safetensors(state_dict: dict[str, torch.Tensor], path: Path) -> None:
    # safetensors forbids shared storage; clone aliased tensors
    seen_ptrs: set[int] = set()
    tensors: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        t = v.detach().cpu().contiguous()
        ptr = t.untyped_storage().data_ptr()
        if ptr in seen_ptrs:
            t = t.clone()
            ptr = t.untyped_storage().data_ptr()
        seen_ptrs.add(ptr)
        tensors[k] = t
    save_file(tensors, str(path))


def main() -> None:
    args = parse_args()

    set_track_meta(False)

    config = Config.from_json(args.config)

    accelerator = Accelerator(
        mixed_precision="fp16",
        gradient_accumulation_steps=config.train_config.gradient_accumulation_steps,
    )
    device = accelerator.device
    print(
        f"[rank {accelerator.process_index}/{accelerator.num_processes}] "
        f"device={device} cuda_count={torch.cuda.device_count()}",
        flush=True,
    )

    n_epochs = config.train_config.n_epochs
    lr_init = config.train_config.optim_config.lr
    patch_size = config.data_config.H_size
    n_channels = config.data_config.n_channels
    model_channels = config.model_config.model_channels
    channel_mult = tuple(config.model_config.channel_mult)
    attention_resolutions = tuple(config.model_config.attention_resolutions)
    batch_size = config.train_config.batch_size_per_rank

    test_subj = args.test_subject
    train_subjs = [i for i in range(12) if i not in (1, test_subj)]  # subject 1 is excluded

    fold_dir = args.output_dir / f"fold{test_subj:02d}"
    if accelerator.is_main_process:
        fold_dir.mkdir(parents=True, exist_ok=True)
    accelerator.print(f"save dir: {fold_dir}")

    dataroot_h = args.data_root / "reference"

    data_opt = {
        "dataroot_H": str(dataroot_h),
        "samples_per_epoch": config.data_config.samples_per_epoch,
        "train_subjs": train_subjs,
    }

    transforms = Compose([
        _global_norm,
        RandScaleIntensity(prob=1.0, factors=0.1),
        CenterSpatialCrop(roi_size=(240, 240, 240)),
        RandSpatialCrop(roi_size=(patch_size, patch_size, patch_size)),
    ])

    train_data = Dataset(data_opt, transform=transforms)
    accelerator.print(f"train: {len(train_data)} crops per epoch from subjects {train_subjs}")

    train_data.cached_volumes = [torch.from_numpy(v).to(device) for v in train_data.cached_volumes]

    # num_workers=0 required for GPU-cached tensors
    train_dataloader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, pin_memory=False, num_workers=0
    )

    netG = UNetModel(
        dims=3,
        image_size=patch_size,
        in_channels=n_channels,
        out_channels=n_channels,
        model_channels=model_channels,
        channel_mult=channel_mult,
        num_res_blocks=config.model_config.num_res_blocks,
        attention_resolutions=attention_resolutions,
        num_heads=config.model_config.num_heads,
        num_heads_upsample=config.model_config.num_heads_upsample,
        num_head_channels=config.model_config.num_head_channels,
        dropout=config.model_config.dropout,
        use_checkpoint=config.model_config.use_checkpoint,
        use_scale_shift_norm=config.model_config.use_scale_shift_norm,
        resblock_updown=config.model_config.resblock_updown,
        use_fp16=config.model_config.use_fp16,  # False: Accelerate handles fp16
        use_new_attention_order=config.model_config.use_new_attention_order,
    )

    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(
        netG.parameters(),
        lr=lr_init,
        weight_decay=config.train_config.optim_config.weight_decay,
    )

    netG, optimizer, train_dataloader = accelerator.prepare(netG, optimizer, train_dataloader)

    netG.train()
    path = AffineProbPath(scheduler=fm_scheduler.CondOTScheduler())
    ckpt_stem = f"flowqmap_fold{test_subj:02d}"

    for epoch in range(n_epochs):
        t_start = time.time()

        for img_H in train_dataloader:
            with accelerator.accumulate(netG):
                t = torch.rand(img_H.shape[0], device=device)
                noise = torch.randn_like(img_H)
                sample = path.sample(x_0=noise, x_1=img_H, t=t)
                pred = netG(sample.x_t, t * 1000.0)
                loss = loss_fn(pred, sample.dx_t)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(netG.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        accelerator.print(
            f"loss: {loss.item():.4E} --- [time: {time.time() - t_start:.4E}] --- [epoch: {epoch:>4d}]"
        )

        if accelerator.is_main_process and (epoch + 1) % config.train_config.save_every == 0:
            state_dict = accelerator.unwrap_model(netG).state_dict()
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": state_dict,
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                fold_dir / f"{ckpt_stem}_epoch{epoch + 1}_ckp.pth",
            )
            _save_safetensors(state_dict, fold_dir / f"{ckpt_stem}_epoch{epoch + 1}.safetensors")
            accelerator.print("Checkpoint saved")

    if accelerator.is_main_process and n_epochs > 0:
        _save_safetensors(accelerator.unwrap_model(netG).state_dict(), args.output_dir / f"{ckpt_stem}.safetensors")
        accelerator.print(f"Saved final model: {args.output_dir / f'{ckpt_stem}.safetensors'}")
    accelerator.end_training()


if __name__ == "__main__":
    main()
