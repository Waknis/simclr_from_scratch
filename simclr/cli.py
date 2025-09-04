from __future__ import annotations
import argparse
from .config import load_config
from .train import pretrain
from .eval_linear import linear_eval

def flatten_override(args_list):
    out = {}
    key = None
    for tok in args_list:
        if tok.startswith("--"):
            key = tok[2:]
            out[key] = None
        else:
            if key is None:
                continue
            out[key] = tok
            key = None
    return out

def deep_update(cfg, dotkey, value):
    keys = dotkey.split(".")
    cur = cfg
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    if isinstance(value, str):
        if value.isdigit():
            value = int(value)
        else:
            try:
                value = float(value)
            except ValueError:
                if value.lower() in ("true", "false"):
                    value = value.lower() == "true"
    cur[keys[-1]] = value

def main():
    parser = argparse.ArgumentParser(description="SimCLR from scratch")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("pretrain")
    p1.add_argument("--config", type=str, required=True)
    p1.add_argument("--override", nargs="*", help="dotlist overrides e.g. --trainer.max_epochs 100", default=[])

    p2 = sub.add_parser("linear_eval")
    p2.add_argument("--config", type=str, required=True)
    p2.add_argument("--ckpt", type=str, default=None)
    p2.add_argument("--override", nargs="*", default=[])

    args, extra = parser.parse_known_args()
    cfg = load_config(args.config)
    overrides = flatten_override(args.override + extra)

    for k, v in overrides.items():
        if v is not None:
            deep_update(cfg, k, v)

    if args.cmd == "pretrain":
        pretrain(cfg)
    elif args.cmd == "linear_eval":
        if args.ckpt:
            cfg.setdefault("eval", {})["ckpt"] = args.ckpt
        linear_eval(cfg)

if __name__ == "__main__":
    main()
