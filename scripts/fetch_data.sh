#!/bin/sh
# Download the FlowQmap sample (subject 11 at R=8, preprocessed from the Deli-CS dataset, BSD-1-Clause) into DATA_ROOT, about 19 GB.
#   sh scripts/fetch_data.sh DATA_ROOT
# The inputs of the other subjects are not distributed; the raw scans are the public Deli-CS dataset (Zenodo 10.5281/zenodo.7697373).
# Needs uv. On a cluster, point HF_HOME and UV_CACHE_DIR away from a small $HOME first.
set -e
DATA_ROOT=${1:?usage: sh scripts/fetch_data.sh DATA_ROOT}
uvx --from 'huggingface_hub>=1' hf download shiran-yu/FlowQmap --repo-type dataset --revision v1.0 --local-dir "$DATA_ROOT"
