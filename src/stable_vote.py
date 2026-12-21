"""Box voting over aligned detections; ignores filenames, labels, and absolute frame times."""
import torch
from torchvision.ops import box_iou, batched_nms


def fuse(row,views=('base','mirror','large'),weights=(1,1,.85),cut=.001, *, nms=.55, peak=.35):
    """Blend the best same-class overlap from each view, penalizing missing votes."""
    if len(views) != len(weights) or any(w<=0 for w in weights):
        raise ValueError("Pass one positive weight per view")
    items=[]
    for key in views:
        a=torch.as_tensor(row[key],dtype=torch.float32).reshape(-1,6)
        items.append(a[a[:,4]>=cut])
    boxes=torch.cat(items)
    if not len(boxes):return boxes
    keep=batched_nms(boxes[:,:4],boxes[:,4],boxes[:,5],nms)[:300]
    seeds=boxes[keep]
    coord=torch.zeros_like(seeds[:,:4]);den=torch.zeros_like(seeds[:,4])
    for a,w in zip(items,weights):
        if not len(a):continue
        mat=box_iou(seeds[:,:4],a[:,:4])
        mat*=seeds[:,5,None]==a[:,5]
        ov,j=mat.max(1)
        score=a[j,4]*(ov>=.50)
        coord+=a[j,:4]*(w*score[:,None])
        den+=w*score
    out=seeds.clone()
    out[:,:4]=coord/den.clamp(min=1e-9)[:,None]
    out[:,4]=peak*seeds[:,4]+(1-peak)*den/sum(weights)
    return out[batched_nms(out[:,:4],out[:,4],out[:,5],nms)]

CATS=['bottle','cup','laptop','cell phone','book','scissors']

def infer(m,im,size,flip,device,conf=.07):
    import cv2
    r=m.predict(cv2.flip(im,1) if flip else im,imgsz=size,conf=conf,iou=.65,device=device,verbose=False)[0]
    b=r.boxes.data.cpu().numpy().copy()
    if flip:b[:,[0,2]]=im.shape[1]-b[:,[2,0]]
    return b.tolist()

def collect(m,small,im,device):
    return dict(shape=im.shape[:2],**{key:infer(model,im,size,flip,device) for key,model,size,flip in [
        ('base',m,640,False),('mirror',m,640,True),('large',m,960,False),
        ('small',small,480,False),('alt',small,640,False)]})

def overlap(a,b):
    x,y,X,Y=a[:4];u,v,U,V=b[:4]
    inter=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v))
    return inter/max(1.,(X-x)*(Y-y)+(U-u)*(V-v)-inter)

def duplicate(a,b):
    """Suppress nested proposals for the same object, including part/whole pairs."""
    if overlap(a,b)>.55:
        return True
    if a[5]!=b[5]:
        return False
    x,y,X,Y=a[:4]
    u,v,U,V=b[:4]
    inter=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v))
    return inter>.83*max(1.,min((X-x)*(Y-y),(U-u)*(V-v)))


def same(a,b):
    return a[5]==b[5] and overlap(a,b)>=.35

def display(b):
    x,y,X,Y,p,c=b;c=int(c)
    return [CATS[c],float(p),[round(x),round(y),round(X-x),round(Y-y)],c]

class Confirm:
    """Causal confirmation only. Every emitted box needs a current frame observation."""
    def __init__(self):
        self.history=[]
        self.last=[]
    def proposals(self,row):
        return fuse(row),row['small']+row['alt']
    def step(self,row):
        voted,backup=self.proposals(row)
        candidates=[b for b in voted.tolist() if b[4]>=.14]
        extra=[]
        for b in sorted(backup,key=lambda x:-x[4]):
            if not ((b[5]==5 and b[4]>=.17) or (b[5]==0 and b[4]>=.80)):continue
            if not any(overlap(b,p)>.48 and p[4]>=b[4] for p in candidates+extra):extra.append(b)
        current=sorted(candidates+extra,key=lambda b:-b[4])
        out=[]
        for b in current:
            if any(duplicate(b,a) for a in out):continue
            h,w=row['shape']
            # A heavily cropped corner needs stronger evidence to open a track.
            corner=(b[0]<.012*w or b[2]>.988*w) and (b[1]<.012*h or b[3]>.988*h)
            strength=sum(any(same(a,b) and a[4]>=.25 for a in old) for old in self.history)
            continuing=any(same(b,a) for a in self.last)
            if corner and b[4]<.50 and not continuing:continue
            if (b[4]>=.72 or (b[4]>=.32 and strength>=2) or (continuing and b[4]>=.18) or
                (b[4]>=.25 and strength>=3)):
                out.append(b)
        self.history=(self.history+[current])[-4:]
        self.last=out
        return list(map(display,out)),list(map(display,candidates)),list(map(display,extra))
