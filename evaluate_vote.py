"""Compare 640 vs. stable and detail modes on prepare_six.py splits, one image per forward.
python evaluate_vote.py --objects objects_11l.pt --data coco_v5 --output comparison.json
No fallback model or temporal logic is used for these still-image metrics.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, box_iou

from stable_vote import CATS, infer, fuse
from detail_vote import detail_fuse, refine_views


def targets(file, h, w):
    labels = file.read_text(encoding="utf8").splitlines()
    gt = np.array([list(map(float, line.split())) for line in labels if line.strip()]).reshape(-1, 5)
    x, y, bw, bh = gt[:, 1:].T
    xy = np.c_[(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h]
    return torch.tensor(xy, dtype=torch.float32), torch.tensor(gt[:, 0], dtype=torch.float32)


def match(pred, boxes, labels):
    if not len(pred) or not len(labels):
        return np.zeros((len(pred), 10), dtype=bool)
    check = SimpleNamespace(iouv=torch.linspace(.5, .95, 10))
    iou = box_iou(boxes, pred[:, :4])
    return BaseValidator.match_predictions(check, pred[:, 5], labels, iou).numpy()


def evaluate(model, data, split, device):
    files = sorted((data / "images" / split).glob("*.jpg"))
    if not files:
        raise FileNotFoundError(f"Empty image split: {split}")
    cuts = {"base": .25, "vote": .32, "detail": .34}
    stats = {key: [] for key in cuts}
    for file in files:
        im = cv2.imread(str(file))
        if im is None:
            raise ValueError(f"Unreadable image: {file}")
        views = {key: infer(model, im, size, flip, device, conf=.001)
                 for key, size, flip in [("base", 640, False), ("mirror", 640, True), ("large", 960, False)]}
        refine_views(views, model, im, device, conf=.001)
        boxes, labels = targets(data / "labels" / split / (file.stem + ".txt"), *im.shape[:2])
        predictions = {"base": torch.tensor(views["base"]).reshape(-1, 6), "vote": fuse(views),
                       "detail": detail_fuse(views)}
        for key, pred in predictions.items():
            # Match a second time after thresholding so discarded boxes cannot claim a target.
            fixed = pred[pred[:, 4] >= cuts[key]]
            hits = int(match(fixed, boxes, labels)[:, 0].sum())
            stats[key].append((match(pred, boxes, labels), pred[:, 4].numpy(), pred[:, 5].numpy(),
                               labels.numpy(), hits, len(fixed)-hits))
    result = {"images": len(files)}
    for key, samples in stats.items():
        parts = list(zip(*samples))
        tp, conf, classes, gt = [np.concatenate(a) for a in parts[:4]]
        ap = ap_per_class(tp, conf, classes, gt)[5]
        present = [CATS[int(k)] for k in np.unique(gt)]
        result[key] = dict(mAP50=float(ap[:, 0].mean()), mAP5095=float(ap.mean()),
                           AP50=dict(zip(present, ap[:, 0].tolist())), threshold=cuts[key],
                           tp=sum(parts[4]), fp=sum(parts[5]), fn=len(gt)-sum(parts[4]))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--objects", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("coco_v5"))
    p.add_argument("--device", default="0")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    model = YOLO(str(args.objects))
    if list(model.names.values()) != CATS:
        p.error("Expected HW4 six-class YOLO11l weights")
    results = {}
    for split in ("val", "test"):
        results[split] = evaluate(model, args.data, split, args.device)
        print(split, results[split], flush=True)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2), encoding="utf8")
