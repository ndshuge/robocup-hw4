"""Six-class transfer learning with explicit class-row preservation and audit."""
from pathlib import Path
import json
import torch
from ultralytics import YOLO

CLASSES={0:'bottle',1:'cup',2:'laptop',3:'cell phone',4:'book',5:'scissors'}
SELECT=[39,41,63,67,73,76]

def initialize():
    model=YOLO('yolo11n.pt')
    assert [model.names[i] for i in SELECT]==list(CLASSES.values())
    net=model.model
    head=net.model[-1]
    # Preserve the feature extractor and all selected learned classification rows.
    for branch in head.cv3:
        old=branch[-1]
        new=torch.nn.Conv2d(old.in_channels,len(SELECT),1,bias=True).to(old.weight)
        with torch.no_grad():
            new.weight.copy_(old.weight[SELECT])
            new.bias.copy_(old.bias[SELECT])
        assert torch.equal(new.weight,old.weight[SELECT])
        branch[-1]=new
    head.nc=len(SELECT)
    head.no=head.nc+4*head.reg_max
    head.shape=None
    net.names=CLASSES.copy()
    net.yaml['nc']=len(SELECT)
    model.save('objects_six_init.pt')

def evaluate(path,tag):
    model=YOLO(path)
    assert model.names==CLASSES
    result=model.val(data=str(Path('coco_subset/data.yaml').resolve()),imgsz=640,batch=16,device=0,workers=0,plots=False,project=str(Path('runs').resolve()),name=tag)
    report={'mAP50':float(result.box.map50),'mAP50_95':float(result.box.map),'classes':{CLASSES[int(i)]:float(a) for i,a in zip(result.box.ap_class_index,result.box.ap50)}}
    Path(tag+'.json').write_text(json.dumps(report,indent=2))
    print(tag,report,flush=True)
    return report

if __name__=='__main__':
    initialize()
    evaluate('objects_six_init.pt','objects_init_eval')
    model=YOLO('objects_six_init.pt')
    model.train(data=str(Path('coco_subset/data.yaml').resolve()),epochs=12,imgsz=640,batch=16,device=0,workers=0,seed=42,optimizer='AdamW',lr0=.00015,lrf=.2,warmup_epochs=.5,freeze=10,degrees=5,flipud=0,mosaic=.15,close_mosaic=4,scale=.25,translate=.05,hsv_s=.3,hsv_v=.2,project=str(Path('runs').resolve()),name='objects_v3',plots=False)
    best='runs/objects_v3/weights/best.pt'
    evaluate(best,'objects_v3_eval')
    before=YOLO('objects_six_init.pt').model.float().state_dict()
    after=YOLO(best).model.float().state_dict()
    changed=[k for k in before if k in after and before[k].shape==after[k].shape and before[k].is_floating_point() and not torch.equal(before[k],after[k])]
    params=set(dict(YOLO(best).model.named_parameters()))
    changed_params=[k for k in changed if k in params]
    assert len(changed_params)>0
    Path('objects_v3_weight_audit.json').write_text(json.dumps({'initial':'objects_six_init.pt','trained':best,'changed_parameters':len(changed_params),'examples':changed_params[:10]},indent=2))
    print('Changed learned parameter tensors:',len(changed_params),flush=True)
