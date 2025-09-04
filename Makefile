.PHONY: test lint format train linear_eval
test:
	pytest -q
lint:
	ruff check .
format:
	black . && isort .
train:
	python -m simclr.cli pretrain --config configs/base.yaml
linear_eval:
	python -m simclr.cli linear_eval --config configs/base.yaml --ckpt runs/simclr_latest.pt
