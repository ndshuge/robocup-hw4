"""Video of freshly computed predictions from separately trained checkpoints.
See train_enhanced.py for reproduction. The original submission models stay unchanged.
In default mode, the submitted YOLO11s contributes high-confidence bottle boxes on empty frames.
For scissors, it also contributes non-overlapping candidates above 0.30 on every scene.
All classes remain eligible. Low-confidence single-frame detections
are suppressed using overlap in the preceding frame. No boxes are interpolated.
Use --stable for three-view box voting and temporal confirmation (stable_vote.py).
Use --detail for five-view small-object fusion and overlapping crop checks.
The JSONL beside the video is a local audit, not ground truth.
"""
import argparse, hashlib, json, subprocess
from pathlib import Path
from functools import lru_cache
from collections import Counter
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

FPS=15
# Fixed excerpts in seconds, including difficult frames. No ground-truth class filters.
SCENES=[
 ('bottle_flip',3,6.9,'水瓶翻转','LittleT889 · CC BY-SA 4.0'),
 ('cup',0,3,'杯子','The wub · CC BY-SA 4.0'),
 ('phone',.5,3.5,'手机','Pittigrilli · CC BY-SA 4.0'),
 ('scissors',2.5,6,'剪刀','Aerra Carnicom · CC BY-SA 4.0'),
 ('book',3,6,'书本','Typotheque · CC BY 3.0'),
 ('laptop',3,7,'桌面多物体','NotFromUtrecht · CC BY-SA 3.0')]
BGR=[(115,229,97),(23,210,253),(245,197,85),(219,137,255),(103,155,253),(255,227,79)]
@lru_cache(None)
def font(size):
    return ImageFont.truetype(ARGS.font,size)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def overlap(a,b):
    x,y,w,h=a;u,v,p,q=b
    area=max(0,min(x+w,u+p)-max(x,u))*max(0,min(y+h,v+q)-max(y,v))
    return area/max(1,w*h+p*q-area)
def predict(model,img,sizes):
    boxes=[]
    for size in sizes:
        r=model.predict(img,imgsz=size,device=ARGS.device,verbose=False,conf=.25,iou=.50)[0]
        for b in r.boxes.data.cpu().tolist():
            x,y,rgt,bot,score,cls=b
            boxes.append((model.names[int(cls)],score,[int(x),int(y),int(rgt-x),int(bot-y)],int(cls)))
    # Suppress duplicate detections within one class across the two input sizes.
    out=[]
    for cls in sorted({b[3] for b in boxes}):
        items=[b for b in boxes if b[3]==cls]
        ids=cv2.dnn.NMSBoxes([b[2] for b in items],[b[1] for b in items],.2499,.45)
        out.extend(items[int(i)] for i in np.asarray(ids).reshape(-1))
    # Resolve near-identical conflicting boxes by score, regardless of class.
    if not out:return []
    ids=cv2.dnn.NMSBoxes([b[2] for b in out],[b[1] for b in out],.2499,.72)
    return [out[int(i)] for i in np.asarray(ids).reshape(-1)]
@lru_cache(32)
def background(title,mode,credit,model,scale):
    im=Image.new('RGB',(1280,720),'#101A29'); d=ImageDraw.Draw(im)
    def text(x,y,s,size,c='#EDF4FA'):
        d.text((x,y),s,font=font(size),fill=c)
    text(28,15,'RoboCup   /   HW4',24,'#8BE6CB')
    text(292,12,title,28)
    text(957,16,mode,21,'#CBD9EA')
    d.rectangle((24,68,930,652),fill='#07101A')
    text(958,86,'模型预测',27)
    text(958,133,model,19,'#B8C9DB')
    text(958,166,scale,14 if 'detail' in model else 18,'#B8C9DB')
    d.line((958,215,1254,215),fill='#3B4B60',width=1)
    text(958,233,'类别',18,'#A8BACD');text(1169,233,'置信度',18,'#A8BACD')
    text(958,612,'小目标复查  /  连续帧确认' if 'detail' in model else '多视角融合  /  连续帧确认' if 'vote' in model else '阈值 0.25   ·   '+('低分框需连续两帧' if 'fallback' in model else '单图检测'),16,'#9EB0C7')
    text(25,670,credit,18,'#B8C9DB')
    return cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
def paint(img,rows,title,mode,credit,model,sizes,stamp):
    canvas=background(title,mode,credit,model,'输入尺寸  '+' + '.join(map(str,sizes))).copy()
    h,w=img.shape[:2];s=min(906/w,584/h);ww,hh=round(w*s),round(h*s)
    ox,oy=24+(906-ww)//2,68+(584-hh)//2
    canvas[oy:oy+hh,ox:ox+ww]=cv2.resize(img,(ww,hh),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)
    def put(msg,x,y,size=.65,color=(232,240,245),th=1):
        cv2.putText(canvas,msg,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,th,cv2.LINE_AA)
    for j,(name,conf,(x,y,bw,bh),idx) in enumerate(rows):
        c=BGR[idx%6]; x1,y1=ox+round(x*s),oy+round(y*s);x2,y2=ox+round((x+bw)*s),oy+round((y+bh)*s)
        cv2.rectangle(canvas,(x1,y1),(x2,y2),c,2,cv2.LINE_AA)
        msg=f'{name} {conf:.2f}';tw=cv2.getTextSize(msg,0,.58,2)[0][0]+12
        ax=min(x1,929-tw);ay=max(94,y1)
        cv2.rectangle(canvas,(ax,ay-25),(ax+tw,ay),c,-1)
        put(msg,ax+5,ay-6,.58,(14,22,28),2)
        if j<7:
            put(name,958,300+40*j,.69,c,2);put(f'{conf:.2f}',1170,300+40*j,.69,c,2)
    if not rows:put('No detection',958,301,.65,(165,181,198))
    if len(rows)>7:put(f'+{len(rows)-7} more',958,580,.55)
    put(stamp,960,692,.54,(210,197,180))
    return canvas

def brand_gallery(path):
    train={sha(f) for f in (path/'images/train').glob('*.jpg')}
    assert train,'Expected extracted brand training images for duplicate check'
    pool=[]
    for f in sorted((path/'images/val').glob('*.jpg')):
        if sha(f) in train:continue
        rows=[list(map(float,l.split())) for l in (path/'labels/val'/f.with_suffix('.txt').name).read_text().splitlines() if l.strip()]
        if rows:
            # Keep images sharp enough to read labels; this does not use prediction scores.
            gray=cv2.imread(str(f),cv2.IMREAD_GRAYSCALE)
            gray=cv2.resize(gray,(640,360),interpolation=cv2.INTER_AREA)
            if cv2.Laplacian(gray,cv2.CV_64F).var()>=55 or len({row[0] for row in rows})==4:
                pool.append((f,rows))
    # Illustrative examples picked by annotation size and variety only, before inference.
    used=set()
    for k in range(4):
        def rank(item):
            f,rs=item
            # Prefer unobstructed medium shots over bottles cut off by image edges.
            candidates=[r for r in rs if int(r[0])==k and .04+r[3]/2<r[1]<.96-r[3]/2
                        and .04+r[4]/2<r[2]<.96-r[4]/2]
            return max((1/(1+abs(r[4]-.55)+abs(r[1]-.50)*.2+abs(r[3]-.14)*.2)
                        for r in candidates),default=0)/(1+.30*abs(len(rs)-1) )
        f,rs=max((v for v in pool if v[0] not in used),key=rank)
        assert rank((f,rs))>0;used.add(f)
        yield f,0
    f,rs=max(pool,key=lambda v:(len(set(r[0] for r in v[1])),min(r[4] for r in v[1])))
    for ang in (0,90,180,270):yield f,ang

def scorecard(path):
    """Draw measured still-image AP, distinct from class presence in video frames."""
    metrics=json.loads(path.read_text(encoding='utf8'))
    im=Image.new('RGB',(1280,720),'#101A29')
    draw=ImageDraw.Draw(im)
    mint='#8BE6CB'
    muted='#ADBED3'
    def text(x,y,label,size,color='#EDF4FA',anchor='lm'):
        draw.text((x,y),label,font=font(size),fill=color,anchor=anchor)
    def pct(number):
        return f'{number*100:.2f}%'

    text(52,48,'RoboCup   /   HW4',24,mint)
    text(330,48,'同一权重下的单图检测对照',29)
    text(1224,48,'COCO 2017   /   子集',21,muted,'rm')
    draw.line((52,90,1224,90),fill='#41536A')
    for x,split,title in [(52,'val','验证集'),(656,'test','测试集')]:
        data=metrics[split]
        old,new=data['vote'],data['detail']
        text(x,132,f"{title}   /   {data['images']} 张   ·   {len(new['AP50'])} 类   ·   mAP50",23,muted)
        text(x,203,pct(old['mAP50']),45)
        text(x+210,201,'→',40,muted)
        text(x+295,203,pct(new['mAP50']),45,mint)
    draw.line((52,262,1224,262),fill='#41536A')
    text(52,307,'验证集各类 AP50',24)
    text(956,307,'三视角',20,muted,'rm')
    text(1204,307,'按目标大小融合',20,mint,'rm')
    for j,(name,cn) in enumerate(zip(['bottle','cup','laptop','cell phone','book','scissors'],
                                     ['水瓶','杯子','笔记本电脑','手机','书本','剪刀'])):
        a,b=[metrics['val'][key]['AP50'][name] for key in ('vote','detail')]
        y=357+j*45
        text(52,y,cn,21)
        for dy,value,col in [(-7,a,'#798EA9'),(3,b,mint)]:
            draw.rectangle((222,y+dy,222+570*value,y+dy+5),fill=col)
        text(956,y,pct(a),21,muted,'rm')
        text(1204,y,pct(b),21,mint,'rm')
    draw.line((52,622,1224,622),fill='#41536A')
    text(52,666,'测试集无剪刀标注。单图评估不含视频连续帧确认、局部复查和轮廓修正。',20,muted)
    text(1224,666,'evaluate_vote.py',19,muted,'rm')
    return cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)


def run(a):
    root=a.repo;dest=a.output; dest.parent.mkdir(parents=True,exist_ok=True)
    objects=YOLO(str(a.objects or root/'six_l/fit/weights/best.pt'))
    fallback=YOLO(str(Path(__file__).resolve().parents[1]/'weights/objects_best.pt'))
    cv2.setNumThreads(2)
    source={} if a.personal else {d['key']:d for d in json.loads((root/'web_tests/sources.json').read_text(encoding='utf-8'))}
    scenes=SCENES
    if a.personal:
        scenes=[(0,5.7,10.6,'桌面水瓶',''),(0,12,16.7,'干扰物测试',''),(0,18.6,23.2,'桌面剪刀',''),(1,0,5,'多物体测试','')]
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    count=0
    try:
        with dest.with_suffix('.jsonl').open('w',encoding='utf8') as audit:
            if not a.personal:
                brand=YOLO(str(a.weights or root/'runs/brand_v5_pilot_soft/weights/best.pt'))
                gallery=list(brand_gallery(a.brand_data))
                for j in (0,1,2,3,4,5,6,7):
                    file,ang=gallery[j]
                    im=cv2.imread(str(file)); im=np.ascontiguousarray(np.rot90(im,-ang//90))
                    rows=predict(brand,im,[640]);audit.write(json.dumps([file.name,'rotation',ang,rows])+'\n')
                    mode='验证照片 · 原始视角' if j<=4 else '同图旋转 · 非实拍角度'
                    title='四品牌同框' if j==4 else ('矿泉水品牌识别' if j<4 else f'旋转测试   {ang}°')
                    board=paint(im,rows,title,mode,'Xie, Chen & Dames (2022)   /   doi:10.5281/zenodo.7065974   /   CC BY 4.0   /   旋转及检测标注','YOLO11n  /  4 brands',[640],file.name)
                    repeat=45 if j==4 else (33 if j<4 else 30)
                    proc.stdin.write(board.tobytes()*repeat);count+=repeat
                    print(file.name,ang,[(b[0],round(b[1],2)) for b in rows],flush=True)
            if a.stable or a.detail:
                import torch
                torch.set_num_threads(2)
                from stable_vote import CATS
                if a.detail:
                    from detail_vote import DetailConfirm as Confirm, collect_detail as collect, tighten_handles
                else:
                    from stable_vote import Confirm, collect
                if any([m.names[i] for i in range(len(m.names))]!=CATS for m in (objects,fallback)):
                    raise ValueError('Expected HW4 six-class models in the original label order')
            for key,start,stop,title,by in scenes:
                if a.stable or a.detail:detector=Confirm()
                if a.personal:
                    file=a.personal[key];credit='手机实拍   /   未参与训练';mode='实拍视频 · 本地复核'
                else:
                    item=source[key];file=a.videos/Path(item['path'].replace('\\','/')).name
                    assert file.stat().st_size==item['size']
                    credit='Wikimedia Commons  /  '+file.name+'  /  '+by+'  /  节选及检测标注';mode='公开实拍视频'
                cap=cv2.VideoCapture(str(file)); assert cap.isOpened(),file
                rate=cap.get(5); next_time=start; stats=Counter();n=0;previous=[]
                if start>0 and a.personal:cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,int(start*rate)-1))
                idx=int(cap.get(cv2.CAP_PROP_POS_FRAMES))-1
                while True:
                    ok,im=cap.read();idx+=1
                    if not ok or idx/rate>=stop:break
                    if idx/rate+1e-6<next_time:continue
                    next_time+=1/FPS
                    if a.stable or a.detail:
                        raw_views=collect(objects,fallback,im,a.device)
                        rows,primary,extra=detector.step(raw_views)
                        if a.detail:
                            for row in rows:
                                if row[0]=='scissors':
                                    row[2]=tighten_handles(im,row[2])
                    else:
                        raw=predict(objects,im,[640])
                        primary=raw
                        extra=[]
                        if not primary or not any(p[0]=='scissors' for p in primary):
                            for b in predict(fallback,im,[480]):
                                if ((not primary and b[0]=='bottle' and b[1]>=.85) or (b[0]=='scissors' and b[1]>=.30)):
                                    if not any(overlap(b[2],p[2])>.40 for p in primary):extra.append(b)
                        raw=primary+extra
                        rows=[b for b in raw if b[1]>=.50 or any(b[0]==p[0] and overlap(b[2],p[2])>=.25 for p in previous)]
                        previous=raw
                    stats.update(set(b[0] for b in rows))
                    audit.write(json.dumps([file.name,idx,idx/rate,rows,primary,extra])+'\n')
                    if a.detail:
                        legend='YOLO11l + 11s detail'
                        sizes=[384,480,640,960,1280] if raw_views['strip'] else [480,640,960,1280]
                    else:
                        legend='YOLO11l + 11s vote' if a.stable else 'YOLO11l + 11s fallback'
                        sizes=[640,960,480] if a.stable else [640,480]
                    board=paint(im,rows,title,mode,credit,legend,sizes,f'{file.stem}   /   {idx/rate:.2f} s')
                    proc.stdin.write(board.tobytes());count+=1;n+=1
                cap.release();assert n>0
                print(file.name,n,dict(stats),flush=True)
            if a.metrics:
                board=scorecard(a.metrics)
                for _ in range(8*FPS):
                    proc.stdin.write(board.tobytes())
                    count+=1
    finally:
        proc.stdin.close();status=proc.wait()
    cap=cv2.VideoCapture(str(dest));assert status==0 and int(cap.get(7))==count and cap.read()[0]
    cap.release();print('Verified',dest,count,count/FPS,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--detail',action='store_true',help='Recheck small objects, crop votes and scissor handles')
    modes.add_argument('--stable',action='store_true',help='Use three-view box voting and temporal confirmation')
    p.add_argument('--metrics',type=Path,help='Append the paired results JSON from evaluate_vote.py')
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--videos',type=Path);p.add_argument('--brand-data',type=Path)
    p.add_argument('--objects',type=Path);p.add_argument('--weights',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--personal',type=Path,nargs=2)
    p.add_argument('--font',default='C:/Windows/Fonts/msyh.ttc')
    p.add_argument('--device',default='0')
    ARGS=p.parse_args()
    if not ARGS.personal and not (ARGS.videos and ARGS.brand_data):p.error('Supply --videos and --brand-data')
    if ARGS.metrics and (not ARGS.detail or ARGS.personal):p.error('--metrics requires the public --detail demo')
    run(ARGS)
