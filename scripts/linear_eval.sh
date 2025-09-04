#!/usr/bin/env bash
set -e
python -m simclr.cli linear_eval --config configs/base.yaml --ckpt runs/simclr_latest.pt "$@"
