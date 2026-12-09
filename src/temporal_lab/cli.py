import argparse
from pathlib import Path
import torch
from .config import Config


def main():
    parser = argparse.ArgumentParser(description="Masked time-series pretraining and transfer benchmark")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Train, evaluate and generate report")
    run.add_argument("--config",type=Path,required=True)
    run.add_argument("--out",type=Path,required=True)
    run.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    report = sub.add_parser("report",help="Regenerate figures from measured artifacts")
    report.add_argument("--run-dir",type=Path,required=True)
    args = parser.parse_args()
    from .report import render
    if args.command == "run":
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA was requested but is not available")
        from .experiment import run as execute
        if args.out.exists() and any(args.out.iterdir()):
            parser.error("Output directory must be new or empty; do not overwrite evidence")
        execute(Config.from_json(args.config),args.out,args.device)
        render(args.out)
    else:
        render(args.run_dir)
