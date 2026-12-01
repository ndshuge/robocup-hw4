from pathlib import Path
from ultralytics import YOLO
import torch
import polars

if __name__=='__main__':
    assert torch.cuda.is_available()
    model=YOLO('yolo11n.pt')
    model.train(data=str(Path('smoke_dataset/data.yaml').resolve()),epochs=12,imgsz=416,batch=16,device=0,workers=0,seed=42,warmup_epochs=1,close_mosaic=3,degrees=20,flipud=0.15,project=str(Path('runs').resolve()),name='pilot',exist_ok=False,plots=False)
    print('PILOT BEST:',Path(model.trainer.save_dir)/'weights'/'best.pt')
