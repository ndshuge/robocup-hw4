"""Evaluate actual model detections on held-out photos and synthetic 90-degree rotations."""
import argparse, csv, json
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

def rotate(img, label, turns):
    h,w=img.shape[:2]
    lab=label.copy()
    for _ in range(turns):
        img=cv2.rotate(img,cv2.ROTATE_90_CLOCKWISE)
        x,y,bw,bh=lab[:,1:].T.copy()
        lab[:,1:]=np.stack([1-y,x,bh,bw],axis=1)
    return img,lab

def xyxy(boxes,w,h):
    z=boxes.copy()
    x,y,bw,bh=z[:,1:].T
    return np.stack([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h],axis=1)

def iou(a,b):
    lo=np.maximum(a[:2],b[:2]); hi=np.minimum(a[2:],b[2:])
    inter=float(np.maximum(hi-lo,0).prod())
    return inter/max(float(np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[2:]-b[:2],0).prod())-inter,1e-9)

def match(result,lab):
    h,w=result.orig_shape
    gt=xyxy(lab,w,h)
    used=set()
    tp=0
    for box in sorted(result.boxes,key=lambda b:float(b.conf.item()),reverse=True):
        cls=int(box.cls.item()); xy=box.xyxy[0].cpu().numpy()
        candidates=[(iou(xy,g),i) for i,g in enumerate(gt) if i not in used and int(lab[i,0])==cls]
        if candidates:
            v,i=max(candidates)
            if v>=.5: used.add(i); tp+=1
    return tp,len(result.boxes)-tp,len(gt)-tp

def make_canvas(result,ident,turns):
    img=result.plot(line_width=2,font_size=20)
    h,w=img.shape[:2]; scale=min(1280/w,720/h)
    resized=cv2.resize(img,(round(w*scale),round(h*scale)))
    canvas=np.full((810,1280,3),30,dtype=np.uint8)
    rh,rw=resized.shape[:2]; y=(720-rh)//2; x=(1280-rw)//2
    canvas[y:y+rh,x:x+rw]=resized
    title=f'HELD-OUT PHOTO | {ident} | '+('original' if turns==0 else f'synthetic image rotation {turns*90} degrees')
    cv2.putText(canvas,title,(20,754),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2,cv2.LINE_AA)
    cv2.putText(canvas,'Actual model predictions | Not a live camera recording',(20,779),cv2.FONT_HERSHEY_SIMPLEX,.6,(220,220,220),1,cv2.LINE_AA)
    cv2.putText(canvas,'Source: Xie, Chen & Dames (2022), DOI 10.5281/zenodo.7065974',(20,801),cv2.FONT_HERSHEY_SIMPLEX,.5,(220,220,220),1,cv2.LINE_AA)
    return canvas

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--weights',required=True); p.add_argument('--dataset',default='extended_dataset'); p.add_argument('--out',default='final_demo')
    a=p.parse_args(); root=Path(a.dataset); out=Path(a.out); out.mkdir(exist_ok=True,parents=True)
    model=YOLO(a.weights)
    paths=sorted((root/'images'/'val').glob('*.jpg'))
    assert paths
    sample=set(np.linspace(0,len(paths)-1,min(12,len(paths)),dtype=int).tolist())
    writer=cv2.VideoWriter(str(out/'demo.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(1280,810))
    assert writer.isOpened()
    frame_count=0; summary={}
    with (out/'angle_metrics.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['angle','image','tp','fp','fn'])
        try:
            for turns in range(4):
                totals=np.zeros(3,dtype=int); seen=0
                for start in range(0,len(paths),16):
                    chunk=paths[start:start+16]
                    arr=[]; labs=[]
                    for path in chunk:
                        img=cv2.imread(str(path))
                        assert img is not None
                        lab=np.array([[float(v) for v in row.split()] for row in (root/'labels'/'val'/(path.stem+'.txt')).read_text().splitlines()],dtype=float).reshape(-1,5)
                        img,lab=rotate(img,lab,turns)
                        arr.append(img);labs.append(lab)
                    results=model.predict(arr,imgsz=416,conf=.25,device=0,verbose=False)
                    for k,(r,lab,path) in enumerate(zip(results,labs,chunk)):
                        m=match(r,lab); totals+=m; seen+=int(len(r.boxes)>0)
                        w.writerow([turns*90,path.name,*m])
                        idx=start+k
                        if idx in sample and (turns==0 or idx in sorted(sample)[::3]):
                            canvas=make_canvas(r,path.name,turns)
                            for _ in range(15):writer.write(canvas)
                            frame_count+=15
                            if idx==min(sample): cv2.imwrite(str(out/f'example_{turns*90}.jpg'),canvas)
                tp,fp,fn=map(int,totals)
                summary[str(turns*90)]={'images':len(paths),'with_detections':seen,'tp':tp,'fp':fp,'fn':fn,'precision':tp/max(tp+fp,1),'recall':tp/max(tp+fn,1)}
                print(turns*90,summary[str(turns*90)],flush=True)
        finally:writer.release()
    cap=cv2.VideoCapture(str(out/'demo.mp4')); ok,_=cap.read(); actual=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
    assert ok and actual==frame_count,(actual,frame_count)
    (out/'angle_summary.json').write_text(json.dumps({'confidence':.25,'iou':.5,'notes':'held-out photos and synthetic rotations, not independent live scenes','metrics':summary,'demo_frames':actual},indent=2))
    print('Video verified:',actual,'frames')
if __name__=='__main__':main()
