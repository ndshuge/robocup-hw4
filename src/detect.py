"""Run the unchanged HW4 checkpoint on a camera or a supplied video.

From the repository root, run python src/detect.py --source input.mp4
Use --weights weights/best.pt for the four water brands.
For the final multi-view demo, see src/train_enhanced.py.
"""
import argparse
from pathlib import Path


def probability(value):
    number = float(value)
    if not 0.0 < number <= 1.0:
        raise argparse.ArgumentTypeError("must be greater than 0 and <= 1")
    return number


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", default=str(Path(__file__).resolve().parents[1] / "weights" / "objects_best.pt"))
    p.add_argument("--source", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=probability, default=0.25)
    p.add_argument("--iou", type=probability, default=0.7)
    p.add_argument("--device", default=None, help="e.g. 0 for CUDA or cpu")
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="demo")
    p.add_argument("--show", action="store_true")
    return p


def run(args, yolo_type=None):
    if args.imgsz < 32 or args.imgsz % 32:
        raise ValueError("imgsz must be a positive multiple of 32")
    if yolo_type is None:
        from ultralytics import YOLO
        yolo_type = YOLO
    source = int(args.source) if args.source.isdecimal() else args.source
    model = yolo_type(args.weights)
    for result in model.predict(
        source=source, stream=True, save=True, show=args.show,
        show_labels=True, show_conf=True, line_width=3,
        imgsz=args.imgsz, conf=args.conf, iou=args.iou,
        agnostic_nms=False, device=args.device,
        project=args.project, name=args.name,
    ):
        print("detections:", len(result.boxes), flush=True)


if __name__ == "__main__":
    p = parser()
    args = p.parse_args()
    if args.imgsz < 32 or args.imgsz % 32:
        p.error("--imgsz must be a positive multiple of 32")
    run(args)
