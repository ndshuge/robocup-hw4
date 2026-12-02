"""Render actual predictions from trained checkpoints on separate licensed test clips."""
import argparse, collections, csv, json, math, subprocess, re, html, hashlib
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parent

def encode(src,dst):
    ffmpeg=next((ROOT/'deps/imageio_ffmpeg/binaries').glob('ffmpeg-*.exe'),None)
    exe=str(ffmpeg) if ffmpeg else 'ffmpeg'
    subprocess.run([exe,'-y','-hide_banner','-loglevel','error','-i',str(src),'-an','-c:v','libx264','-preset','fast','-crf','24','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)],check=True)
    cap=cv2.VideoCapture(str(dst)); ok,_=cap.read(); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
    assert ok and n>0
    return n

def canvas(result,lines):
    im=result.plot(line_width=2,font_size=15)
    h,w=im.shape[:2]; scale=min(960/w,540/h)
    rh,rw=round(h*scale),round(w*scale)
    out=np.full((600,960,3),20,np.uint8)
    out[(540-rh)//2:(540-rh)//2+rh,(960-rw)//2:(960-rw)//2+rw]=cv2.resize(im,(rw,rh))
    for i,line in enumerate(lines):
        cv2.putText(out,line,(12,556+19*i),cv2.FONT_HERSHEY_SIMPLEX,.43,(230,230,230),1,cv2.LINE_AA)
    return out

def render(model,source,out,credits=None,seconds=None,conf=.25):
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(source)); assert cap.isOpened(),source
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps<1 or fps>120: fps=25.
    stride=max(1,round(fps/15)); rate=fps/stride
    temp=out/'temporary.mp4'; dst=out/'demo.mp4'
    writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),rate,(960,600))
    assert writer.isOpened()
    n=0; seen=0; idx=-1;counts=collections.Counter();predictions=[]
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            idx+=1
            if seconds is not None and idx/fps>=seconds: break
            if idx%stride: continue
            result=model.predict(frame,imgsz=640,conf=conf,device=0,verbose=False,agnostic_nms=True)[0]
            rows=[]
            for b in result.boxes:
                cls=model.names[int(b.cls.item())]; score=float(b.conf.item())
                counts[cls]+=1; rows.append([idx,round(idx/fps,3),cls,round(score,5),*map(float,b.xyxy[0].cpu().tolist())])
            predictions.extend(rows);seen+=int(bool(rows));n+=1
            lines=['Actual trained-model predictions | '+source.name,credits or 'Original recording supplied for coursework','Frame '+str(idx)+' | confidence threshold '+str(conf)]
            writer.write(canvas(result,lines))
    finally:
        writer.release();cap.release()
    assert n>0
    actual=encode(temp,dst); assert actual==n,(actual,n)
    temp.unlink()
    report={'source':source.name,'model_classes':model.names,'input_fps':fps,'sampling_stride':stride,'output_fps':rate,'frames':n,'seconds':n/rate,'frames_with_detections':seen,'predicted_class_counts':dict(counts),'threshold':conf,'note':'Prediction counts are not ground-truth accuracy.'}
    (out/'report.json').write_text(json.dumps(report,indent=2))
    with (out/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['frame','time','class','conf','x1','y1','x2','y2']);w.writerows(predictions)
    print(out.name,report,flush=True)
    return report

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--weights',required=True);ap.add_argument('--source');ap.add_argument('--out',required=True);ap.add_argument('--web',action='store_true');ap.add_argument('--conf',type=float,default=.25)
    a=ap.parse_args();model=YOLO(a.weights);out=Path(a.out)
    if a.web:
        for r in json.loads((ROOT/'web_tests/sources.json').read_text(encoding='utf-8')):
            assert r.get('verified') and r['license_url']
            source=ROOT/r['path']
            artist=html.unescape(re.sub('<[^>]+>','',r['artist'])).encode('ascii','ignore').decode().strip()
            credit=artist+' | '+r['license']+' | Wikimedia Commons (source in README)'
            render(model,source,out/r['key'],credit,seconds=12,conf=a.conf)
    else:
        render(model,a.source,out,conf=a.conf)
if __name__=='__main__':main()
