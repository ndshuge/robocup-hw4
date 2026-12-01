from pathlib import Path
from ultralytics import YOLO
import torch

if __name__=='__main__':
    assert torch.cuda.is_available()
    model=YOLO('runs/pilot/weights/best.pt')
    model.train(data=str(Path('extended_dataset/data.yaml').resolve()),epochs=12,imgsz=416,batch=32,device=0,workers=0,seed=42,warmup_epochs=1,close_mosaic=3,degrees=30,flipud=0.15,project=str(Path('runs').resolve()),name='extended',exist_ok=False,plots=False)
    print('EXTENDED BEST:',Path(model.trainer.save_dir)/'weights'/'best.pt')
