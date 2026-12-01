"""Run detection on a real camera or a supplied video."""
import argparse
from ultralytics import YOLO

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--weights',required=True)
    p.add_argument('--source',required=True)
    args=p.parse_args()
    source=int(args.source) if args.source.isdecimal() else args.source
    model=YOLO(args.weights)
    for result in model.predict(source=source,stream=True,save=True,show_labels=True,show_conf=True,conf=0.25,project='runs',name='demo'):
        print('detections:',len(result.boxes))
