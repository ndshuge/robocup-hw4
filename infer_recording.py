import argparse,csv,json
from collections import Counter
from pathlib import Path
import cv2
from ultralytics import YOLO
import torch

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',required=True)
    p.add_argument('--weights',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--conf',type=float,default=.25)
    p.add_argument('--classes',nargs='*',default=None,help='Optional model class names')
    a=p.parse_args()
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    cap=cv2.VideoCapture(a.source)
    assert cap.isOpened()
    fps=cap.get(cv2.CAP_PROP_FPS)
    expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert fps>0 and expected>0
    model=YOLO(a.weights)
    assert torch.cuda.is_available()
    selected=None if a.classes is None else [i for i,n in model.names.items() if n in a.classes]
    if a.classes is not None: assert len(selected)==len(a.classes),(a.classes,selected)
    counts=Counter(); frames=0; with_det=0; writer=None
    with (out/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['frame','seconds','class','confidence','x1','y1','x2','y2'])
        try:
            for r in model.predict(source=a.source,stream=True,imgsz=a.imgsz,conf=a.conf,device=0,verbose=False,agnostic_nms=True,classes=selected):
                canvas=r.plot(line_width=3,font_size=20)
                h,ww=canvas.shape[:2]
                scale=min(1,1280/max(h,ww))
                if scale<1: canvas=cv2.resize(canvas,(round(ww*scale/2)*2,round(h*scale/2)*2))
                if writer is None:
                    writer=cv2.VideoWriter(str(out/'detected.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(canvas.shape[1],canvas.shape[0]))
                    assert writer.isOpened()
                writer.write(canvas)
                frames+=1
                if len(r.boxes): with_det+=1
                for b in r.boxes:
                    cls=model.names[int(b.cls.item())];counts[cls]+=1
                    w.writerow([frames,round((frames-1)/fps,4),cls,round(float(b.conf.item()),5),*map(float,b.xyxy[0].cpu().tolist())])
                if frames in (1,60,120,180,240,300):
                    cv2.imwrite(str(out/f'frame_{frames:04}.jpg'),canvas)
        finally:
            cap.release()
            if writer: writer.release()
    check=cv2.VideoCapture(str(out/'detected.mp4'));ok,_=check.read();actual=int(check.get(cv2.CAP_PROP_FRAME_COUNT));check.release()
    assert ok and actual==frames and abs(frames-expected)<=1,(actual,frames,expected)
    report={'source':Path(a.source).name,'weights':Path(a.weights).name,'confidence':a.conf,'image_size':a.imgsz,'fps':fps,'frames':frames,'seconds':frames/fps,'frames_with_detections':with_det,'predicted_class_counts':dict(counts),'note':'Model outputs, not ground truth; brands may be misclassified on unseen products.'}
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
