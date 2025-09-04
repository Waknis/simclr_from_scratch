# SimCLR From Scratch — CIFAR-10 (PyTorch)

A compact, production-quality reimplementation of SimCLR for self-supervised visual representation learning on CIFAR-10, plus a linear-probe evaluation. The goal is to show both research judgment and engineering hygiene in one repo.

## What this demonstrates
- **Research**: correct SimCLR pipeline (augmentations → ResNet encoder → MLP projection → NT-Xent loss) and a standard linear-probe protocol.
- **Engineering**: modular code, config-driven experiments, tests, CI, Docker, Conda/pip envs, CSV + TensorBoard logging, and automatic CUDA/MPS/CPU selection.

## Method (SimCLR in brief)

For each image, generate two stochastic views via augmentations. Encode each view with a CNN backbone, project to a normalized embedding, and train with NT-Xent so positives (two views of the same image) are close and in-batch negatives are pushed apart. After pretraining, freeze the encoder and train a linear classifier to measure representation quality.

## How to run (smoke test)

This quick run verifies the full pipeline end-to-end on a small schedule. It's intended as a sanity check, not a final performance number.

```bash
# environment (Conda recommended)
conda env create -f environment.yml
conda activate simclr
# or: python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# quick sanity pretrain + linear probe
python -m simclr.cli pretrain --config configs/small.yaml
python -m simclr.cli linear_eval --config configs/small.yaml --ckpt runs/simclr_latest.pt
```

Apple Silicon (MPS) is detected automatically. If you hit memory limits, lower batch size, e.g. `--data.batch_size 128`.

## What to expect (without numbers)
- The smoke test will print a linear-probe accuracy at the end of evaluation to confirm everything is wired correctly.
- For meaningful accuracy, extend training (e.g., increase `--trainer.max_epochs`) or use `configs/base.yaml`.

## Technical highlights
- **Core**: Two-crop views, CIFAR-appropriate augmentations, projection head, L2-normalized embeddings, NT-Xent loss.
- **Training**: cosine LR with warmup, optional AMP, gradient clipping, checkpointing, deterministic seeds (where practical).
- **UX**: CLI overrides (`--trainer.max_epochs 50 --optim.lr 0.3`), CSV logs (`runs/logs.csv`), TensorBoard (`runs/tb`).
- **Quality bar**: unit tests (pytest), pre-commit hooks, GitHub Actions CI, Dockerfile, Conda and pip environments.

## Repository layout

```
simclr/
  augmentations.py   # SimCLR augs + TwoCrop
  data.py            # CIFAR-10 loader with two-view transform
  model.py           # ResNet encoder + projection head
  losses.py          # NT-Xent
  train.py           # pretraining loop (logging, AMP, schedulers)
  eval_linear.py     # frozen-encoder linear probe
  cli.py             # CLI entrypoints

configs/
  base.yaml          # baseline schedule
  small.yaml         # smoke-test schedule

tests/               # minimal correctness checks
.github/workflows/   # CI (lint + tests on push/PR)
```

## Notes & caveats
- Some YAML parsers can treat scientific notation oddly; if needed, write `weight_decay: 0.0001` instead of `1e-4`, or override via CLI: `--optim.weight_decay 0.0001`.
- The torchvision libjpeg warning on macOS is harmless for this repo; installing jpeg/libpng via conda removes it.

## License

MIT

## Citation

```bibtex
@software{simclr_from_scratch,
  author  = {Mihir Waknis},
  title   = {SimCLR From Scratch — CIFAR-10 (PyTorch)},
  year    = {2025},
  license = {MIT}
}
```