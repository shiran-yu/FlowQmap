#!/usr/bin/env python3
"""In-vivo 3D-TGAS TSMI dataset for FlowQmap training."""

import glob
import os
import re

import numpy as np
import scipy.io as sio
from torch.utils.data import Dataset


class Dataset_TGAS_tsmi_clean(Dataset):
    """In-memory reference TSMI volumes for one training fold."""

    def __init__(self, opt, transform=None):
        self.transform = transform

        # match by subject ID in filename, not list order
        files_by_subject = {}
        for path in glob.glob(os.path.join(opt["dataroot_H"], "subject*.mat")):
            match = re.fullmatch(r"subject(\d+)\.mat", os.path.basename(path))
            if match:
                files_by_subject[int(match.group(1))] = path
        missing = [subject for subject in opt["train_subjs"] if subject not in files_by_subject]
        if missing:
            raise FileNotFoundError(f"No reference volume for subjects {missing} in {opt['dataroot_H']!r}")
        self.files_H = [files_by_subject[subject] for subject in opt["train_subjs"]]

        self.cached_volumes = []
        for path in self.files_H:
            xm = sio.loadmat(path)["out"][0, 0]["xm_rec"]
            vol = np.concatenate([xm.real, xm.imag], axis=0).astype(np.float32)
            self.cached_volumes.append(vol)

        self._length = opt.get("samples_per_epoch") or len(self.files_H)

    def __getitem__(self, index):
        img_H = self.cached_volumes[index % len(self.files_H)]
        if self.transform:
            img_H = self.transform(img_H)
        return img_H

    def __len__(self):
        return self._length
