"""Portable command-line entry point for the bundled STC-YOLO source."""
from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ("stc-yolo", "yolov8", "yolov8-cem", "yolov8-p2", "yolov8-p2-cem")


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="List the bundled model names.")
    smoke = commands.add_parser("smoke", help="Check model construction with a synthetic tensor.")
    smoke.add_argument("--model", choices=MODELS, default="stc-yolo")
    smoke.add_argument("--all", action="store_true", help="Check all bundled configurations.")
    train = commands.add_parser("train", help="Train using a user-provided dataset definition.")
    train.add_argument("--model", choices=MODELS, default="stc-yolo")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--epochs", type=int)
    train.add_argument("--batch", type=int, default=4)
    train.add_argument("--seed", type=int, default=0)
    evaluate = commands.add_parser("evaluate", help="Evaluate a user-provided trained checkpoint.")
    evaluate.add_argument("--weights", type=Path, required=True)
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--split", choices=("train", "val", "test"), default="test")
    evaluate.add_argument("--batch", type=int, default=4)
    predict = commands.add_parser("predict", help="Predict using user-provided images and weights.")
    predict.add_argument("--weights", type=Path, required=True)
    predict.add_argument("--source", type=Path, required=True)
    predict.add_argument("--conf", type=float, default=0.25)
    for command in (train, evaluate, predict):
        command.add_argument("--device", help="Optional device selected for the user's environment.")
        command.add_argument("--imgsz", type=int, default=640)
        command.add_argument("--output", type=Path, default=Path("runs"))
    return result


def require_file(p, value, label):
    if not value.is_file():
        p.error(label + " must be an existing user-provided file.")


def finite_tree(value, torch):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, (list, tuple)):
        return bool(value) and all(finite_tree(x, torch) for x in value)
    if isinstance(value, dict):
        return bool(value) and all(finite_tree(x, torch) for x in value.values())
    return True


def main():
    p = parser()
    args = p.parse_args()
    if args.action == "list":
        print("\n".join(MODELS))
        return
    for field in ("data", "weights"):
        if hasattr(args, field):
            require_file(p, getattr(args, field), "--" + field)
    if args.action == "predict" and not args.source.exists():
        p.error("--source must be an existing user-provided file or directory.")

    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".runtime"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import yaml
    import torch
    from ultralytics import YOLO, settings
    from ultralytics.nn.tasks import DetectionModel

    settings.update({"sync": False})
    if args.action == "smoke":
        torch.set_num_threads(2)
        for name in MODELS if args.all else (args.model,):
            config = yaml.safe_load((ROOT / "configs/models" / (name + ".yaml")).read_text(encoding="utf8"))
            model = DetectionModel(copy.deepcopy(config), ch=3, nc=1, verbose=False).cpu().eval()
            with torch.inference_mode():
                output = model(torch.zeros(1, 3, 64, 64))
            if not finite_tree(output, torch):
                raise RuntimeError("Non-finite output for " + name)
            print("PASS " + name)
        return

    common = {"imgsz": args.imgsz, "project": str(args.output), "exist_ok": False}
    if args.device is not None:
        common["device"] = args.device
    if args.action == "train":
        config = ROOT / "configs/models" / (args.model + ".yaml")
        options = yaml.safe_load((ROOT / "configs/train.yaml").read_text(encoding="utf8"))
        options.update(common)
        options.update(data=str(args.data), batch=args.batch, seed=args.seed, name=args.model, amp=False)
        if args.epochs is not None:
            options["epochs"] = args.epochs
        YOLO(str(config), task="detect").train(**options)
    elif args.action == "evaluate":
        YOLO(str(args.weights), task="detect").val(
            **common, data=str(args.data), split=args.split, batch=args.batch,
            conf=0.001, iou=0.7, max_det=300, name="evaluation"
        )
    else:
        YOLO(str(args.weights), task="detect").predict(
            **common, source=str(args.source), conf=args.conf, iou=0.7,
            max_det=300, save=True, name="prediction"
        )


if __name__ == "__main__":
    main()
