<!-- paper-release:begin header -->
# FlowQmap: Flow Matching with Training-Free Physics Consistency for Fast Multi-Parametric Quantitative MRI<br><sub>Official PyTorch Implementation</sub>

[![arXiv](https://img.shields.io/badge/arXiv-2612.24425-b31b1b.svg)](https://arxiv.org/abs/2612.24425)&nbsp;[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-weights-yellow)](https://huggingface.co/shiran-yu/FlowQmap)

<p align="center"><img src="assets/teaser.png" width="100%"></p>

<p align="center"><sub>Each of K iterations denoises with the flow-matching prior, enforces k-space data consistency and projects onto the Bloch manifold by dictionary matching.</sub></p>
<!-- paper-release:end header -->

<!-- paper-release:begin about -->
FlowQmap reconstructs T1, T2 and proton-density maps from accelerated 3D magnetic resonance fingerprinting (MRF) scans. Its only learned part is an unconditional flow-matching prior over 3D patches of the time series of magnetisation images (TSMI); k-space data consistency and in-loop Bloch dictionary matching enter only at inference, so one checkpoint serves every acceleration of the same trajectory design without retraining. The weights are 11 checkpoints, one per leave-one-subject-out fold of the paper's evaluation: fold NN was trained without subject NN.

Not yet released: data preprocessing, from the raw Deli-CS scans to the R=4 and R=8 inputs.
<!-- paper-release:end about -->

<!-- paper-release:begin citation -->
```bibtex
@inproceedings{yu2027flowqmap,
  title     = {{FlowQmap}: Flow Matching with Training-Free Physics Consistency for Fast Multi-Parametric Quantitative {MRI}},
  author    = {Shiran Yu and Alin Achim and Mohammad Golbabaee},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027},
  eprint    = {2612.24425},
  archivePrefix = {arXiv},
}
```
<!-- paper-release:end citation -->

<!-- paper-release:begin preparation -->
## Preparation

Python 3.13, CUDA 12.8, and one NVIDIA GPU with at least 48 GB of memory (peak 44 GB); tested on NVIDIA GH200 (Isambard-AI) with PyTorch 2.11.

```sh
uv sync --locked
```

Data:

- **Deli-CS in vivo 3D MRF** (BSD-1-Clause): https://huggingface.co/datasets/shiran-yu/FlowQmap; `sh scripts/fetch_data.sh data`. The link holds a sample, subject 11 at R=8 (about 19 GB), which we preprocessed from the raw Deli-CS scans ([Zenodo 10.5281/zenodo.7697373](https://doi.org/10.5281/zenodo.7697373)); the other subjects need the preprocessing code, which will be released soon. The sample and the weights are gated: log in with `uvx --from 'huggingface_hub>=1' hf auth login` and request access on both Hugging Face pages; access is granted at once.

Weights:

```sh
uvx --from 'huggingface_hub>=1' hf download shiran-yu/FlowQmap --revision v1.0 --local-dir weights
```
<!-- paper-release:end preparation -->

<!-- paper-release:begin usage -->
## Usage

Smoke evaluation (about 5 minutes, one volume at R=8):

```sh
uv run python reconstruct.py --R 8 --subjects 11 --weights_dir weights --data_root data --output_dir outputs
```

Expected output on the smoke subset: `T1 MAPE R=8 (%) 4.428, T2 MAPE R=8 (%) 6.193, TSMI CD R=8 (1e-3) 0.6814`.

Full evaluation (about 2 hours, 22 volumes on one GPU; needs the inputs of all 11 subjects): `sbatch scripts/slurm/full_eval.sbatch` (add your account and partition), or run:

```sh
uv run python reconstruct.py --R 8 4 --subjects all --weights_dir weights --data_root data --output_dir outputs
```

Training (about 96 GPU-hours per fold on 4 GH200):

```sh
uv run python -m accelerate.commands.launch --num_processes=4 --mixed_precision=fp16 train.py --test_subject 11 --data_root data --output_dir outputs
```
<!-- paper-release:end usage -->

<!-- paper-release:begin results -->
## Results

Deli-CS in vivo 3D MRF, 11 subjects (LOSO).

|  | T1 MAPE (%) | T2 MAPE (%) | TSMI CD (1e-3) |
| --- | --- | --- | --- |
| R=8 | 5.02 | 6.91 | 0.85 |
| R=4 | 4.02 | 5.64 | 0.57 |

The released weights reproduce every value with the full evaluation.
<!-- paper-release:end results -->

<!-- paper-release:begin licence -->
## Licence

Code: MIT (see `LICENSE`).
Weights: cc-by-nc-4.0. Training data: Deli-CS in vivo 3D MRF (BSD-1-Clause).
Third-party code is listed in `THIRD_PARTY.md`.
<!-- paper-release:end licence -->

`uv sync` also installs the [flow_matching](https://github.com/facebookresearch/flow_matching) library (CC BY-NC 4.0),
which only training imports.

<!-- paper-release:begin acknowledgements -->
## Acknowledgements

The authors acknowledge the use of resources provided by the Isambard-AI National AI Research Resource (AIRR). Isambard-AI is operated by the University of Bristol and is funded by the UK Government's Department for Business, Innovation, Science and Trade (DBIST) via UK Research and Innovation; and the Science and Technology Facilities Council [ST/AIRR/I-A-I/1023]. MG acknowledges support from EPSRC grant EP/X001091/1.
<!-- paper-release:end acknowledgements -->
