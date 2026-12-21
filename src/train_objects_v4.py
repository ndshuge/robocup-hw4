"""Fine-tune a larger YOLO11s model on the expanded, annotated COCO subset."""
from pathlib import Path
import json, torch
from ultralytics import YOLO
CLASSES={0:'bottle',1:'cup',2:'laptop',3:'cell phone',4:'book',5:'scissors'}
SELECT=[39,41,63,67,73,76]
def init_model():
    model=YOLO("yolo11s.pt")
    assert [model.names[i] for i in SELECT]==list(CLASSES.values())
    net=model.model
    head=net.model[-1]
    for branch in head.cv3:
        old=branch[-1]
        new=torch.nn.Conv2d(old.in_channels,len(SELECT),1,bias=True).to(old.weight)
        with torch.no_grad():
            new.weight.copy_(old.weight[SELECT])
            new.bias.copy_(old.bias[SELECT])
        branch[-1]=new
    head.nc=len(SELECT)
    head.no=head.nc+4*head.reg_max
    head.shape=None
    net.names=CLASSES.copy()
    net.yaml["nc"]=len(SELECT)
    model.save("objects_s_init.pt")
def evaluate(path,tag):
    model=YOLO(path)
    result=model.val(data=str(Path("coco_v4/data.yaml").resolve()),imgsz=640,batch=8,device=0,workers=0,plots=False,project=str(Path("runs").resolve()),name=tag)
    result={"mAP50":float(result.box.map50),"mAP50_95":float(result.box.map),"classes":{CLASSES[int(i)]:float(a) for i,a in zip(result.box.ap_class_index,result.box.ap50)}}
    Path(tag+".json").write_text(json.dumps(result,indent=2))
    print(tag,result,flush=True)
if __name__=="__main__":
    init_model()
    evaluate("objects_s_init.pt","objects_s_init_eval")
    m=YOLO("objects_s_init.pt")
    m.train(data=str(Path("coco_v4/data.yaml").resolve()),epochs=8,imgsz=640,batch=16,device=0,workers=0,seed=42,optimizer="AdamW",lr0=.00006,lrf=.25,warmup_epochs=.5,freeze=10,degrees=8,flipud=0,mosaic=.1,close_mosaic=3,scale=.2,translate=.04,hsv_s=.25,hsv_v=.15,project=str(Path("runs").resolve()),name="objects_v4",plots=False)
    best="runs/objects_v4/weights/best.pt"
    evaluate(best,"objects_v4_eval")
    before=YOLO("objects_s_init.pt").model.float().state_dict()
    trained=YOLO(best).model.float()
    params=set(dict(trained.named_parameters()))
    changed=[k for k,v in trained.state_dict().items() if k in params and k in before and before[k].shape==v.shape and not torch.equal(before[k],v)]
    assert changed
    Path("objects_v4_weight_audit.json").write_text(json.dumps({"initial":"objects_s_init.pt","trained":best,"changed_parameters":len(changed),"examples":changed[:10]},indent=2))
    print("Changed tensors:",len(changed),flush=True)
