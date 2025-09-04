#!/usr/bin/env bash
set -e
python -m simclr.cli pretrain --config configs/base.yaml "$@"
