"""Scale-aware fusion for small objects and square-crop confirmation in videos."""
import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms
from stable_vote import Confirm, collect, fuse, infer, overlap, same, display


def refine_views(row, model, im, device, conf=.07):
    row['flip960']=infer(model,im,960,True,device,conf)
    row['high']=infer(model,im,1280,False,device,conf)
    row['shape']=im.shape[:2]


def detail_fuse(row):
    """Keep the original vote on large objects. Add a mirror and a larger view for small boxes."""
    old=fuse(row)
    zoom=fuse(row,('base','mirror','large','flip960','high'),(1,1,1,1,1),nms=.60,peak=.15)
    h,w=row['shape']

    def small(boxes):
        return (boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])<.10*h*w

    pred=torch.cat((old[~small(old)],zoom[small(zoom)]))
    return pred[batched_nms(pred[:,:4],pred[:,4],pred[:,5],.60)]


def strip_boxes(model, im, device):
    """Scan overlapping squares along the long axis. Ignore cut objects at internal edges."""
    h,w=im.shape[:2]
    d=min(w,h)
    if max(h,w)<1.25*d:
        return []
    offsets=[(round(t*(w-d)/4),round(t*(h-d)/4)) for t in range(5)]
    crops=[im[y:y+d,x:x+d] for x,y in offsets]
    result=model.predict(crops,imgsz=384,conf=.12,iou=.65,device=device,verbose=False)
    boxes=[]
    for (x,y),pred in zip(offsets,result):
        group=[]
        for l,t,r,b,p,c in pred.boxes.data.cpu().tolist():
            if (x and l<.015*d) or (y and t<.015*d):
                continue
            if (x+d<w and r>.985*d) or (y+d<h and b>.985*d):
                continue
            group.append([l+x,t+y,r+x,b+y,p,c])
        boxes.append(group)
    return boxes


def collect_detail(model,small,im,device):
    row=collect(model,small,im,device)
    refine_views(row,model,im,device)
    row['strip']=strip_boxes(small,im,device)
    return row


class DetailConfirm(Confirm):
    def proposals(self,row):
        backup=row['small']+row['alt']
        for i,group in enumerate(row['strip']):
            for box in group:
                if box[5]!=5 or box[4]<.25:
                    continue
                support=any(b[5]==box[5] and overlap(box,b)>.55
                            for j,other in enumerate(row['strip']) if j!=i for b in other)
                tracked=any(b[5]==box[5] and overlap(box,b)>.60 for b in self.last)
                if support or tracked:
                    backup.append(box)
        # Full-frame scissors can cross the size cutoff when an object enters the image.
        backup.extend(b for b in fuse(row).tolist() if b[5]==5 and b[4]>=.17)
        return detail_fuse(row),backup

    def step(self,row):
        _,primary,extra=super().step(row)
        filtered=[]
        for b in self.last:
            if b[5]==5 and any(same(b,a) for a in filtered):
                continue
            filtered.append(b)
        self.last=filtered
        return list(map(display,filtered)),primary,extra


def tighten_handles(im, box):
    """Return a tighter xywh only if one compact foreground component has two handle holes."""
    h,w=im.shape[:2]
    x,y,bw,bh=box
    if min(bw,bh)<40 or bw*bh>.22*h*w:
        return box
    left=max(0,round(x-.15*bw))
    top=max(0,round(y-.20*bh))
    patch=im[top:round(y+1.20*bh),left:round(x+1.15*bw)]
    if not patch.size:
        return box
    scale=360/max(patch.shape[:2])
    patch=cv2.resize(patch,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    lab=cv2.cvtColor(cv2.GaussianBlur(patch,(5,5),0),cv2.COLOR_BGR2LAB).astype(np.float32)
    # Estimate the dominant surface colour in the local neighbourhood.
    border=np.concatenate([lab[:8].reshape(-1,3),lab[-8:].reshape(-1,3),
                           lab[:,:8].reshape(-1,3),lab[:,-8:].reshape(-1,3)])
    delta=(lab-np.median(border,axis=0))*[.24,1,1]
    dist=np.linalg.norm(delta,axis=2)
    if np.mean(dist<16)<.32:
        return box
    area=bw*bh*scale**2
    for threshold in (25,32,20,40):
        mask=(dist>threshold).astype('uint8')
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        contours,tree=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        candidates=[]
        for i,c in enumerate(contours):
            a=cv2.contourArea(c)
            if not .15*area<a<.85*area or tree[0,i,3]!=-1:
                continue
            u,v,p,q=cv2.boundingRect(c)
            if not .34*area<p*q<.92*area or a<.45*p*q:
                continue
            holes=[cv2.contourArea(contours[j]) for j in np.flatnonzero(tree[0,:,3]==i)
                   if cv2.contourArea(contours[j])>.045*a]
            if len(holes)!=2 or min(holes)<.3*max(holes) or sum(holes)>.7*a:
                continue
            xx=round(left+u/scale)
            yy=round(top+v/scale)
            ww=round(p/scale)
            hh=round(q/scale)
            inter=max(0,min(x+bw,xx+ww)-max(xx,x))*max(0,min(y+bh,yy+hh)-max(y,yy))
            if inter>.84*ww*hh:
                candidates.append([xx,yy,ww,hh])
        if len(candidates)==1:
            return candidates[0]
    return box
