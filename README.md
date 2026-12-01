# HW4 日常物品检测：矿泉水瓶品牌识别

## 作业内容
基于 YOLO11n 迁移学习，识别 Aquafina、Deer、Kirkland、Nestle 四种矿泉水瓶品牌。训练和推理由本地 RTX 5060 Laptop GPU 实际执行。本作业使用 AI 辅助编写和整理代码。

## 结果与文件
- `best.pt`：经过实际训练得到的模型权重。
- `demo.mp4`：36 秒检测演示，画面来自公开数据集的留出照片及其合成旋转版本，框、品牌、置信度由模型实际推理生成，不是现场实时摄像头录像。
- `training_results.csv`、`training_args.yaml`：扩展训练记录及配置。
- `angle_summary.json`、`angle_metrics.csv`：角度实验的汇总与逐图记录。
- `split_report.json`：扩展训练与验证样本 ID，避免样本重复。
- `example_*.jpg`：角度测试的示例画面。

## 数据与训练
数据来源：Xie, Chen & Dames (2022), Experimental Datasets and Processing Codes for the Semantic PHD Filter. DOI: [10.5281/zenodo.7065974](https://doi.org/10.5281/zenodo.7065974)。原始数据集及照片采用 CC BY 4.0。初始模型使用 Ultralytics YOLO11n 公开预训练权重。

由于原始归档下载较慢，本次实际使用其已完整取得的部分样本。先用 210 张训练图、50 张内部验证图进行 12 轮初步训练，再用 750 张训练图、150 张内部留出图进行 12 轮扩展训练。扩展训练集包含 2560 个标注目标，验证集包含 465 个标注目标。按图像编号分组留出，未使用数据发布者的官方验证集；内部留出不代表独立场景泛化能力。

环境：Python 3.10，Ultralytics 8.4.224，PyTorch 2.11.0+cu128，CUDA 12.8。输入尺寸 416，扩展训练 batch=32，随机种子 42。

最后一轮内部验证：mAP50 86.84%，mAP50–95 57.71%，precision 90.87%，recall 75.64%（Ultralytics 验证统计）。

## 角度测试
在同一组 150 张内部留出图上，以置信度 0.25、类别一致且 IoU≥0.5 为匹配条件。

| 图像角度 | Precision | Recall |
|---|---:|---:|
| 原图 | 82.26% | 82.80% |
| 90° | 49.40% | 17.63% |
| 180° | 77.21% | 71.40% |
| 270° | 50.86% | 19.14% |

**局限：**目前只覆盖一种物品类别（水瓶）的四种品牌，未完成新增其他物品类别；90°/270°合成旋转的漏检率仍较高；没有完成现场多物品实拍或物体实际摆放角度验证，不将合成图像旋转等同于现场测试。

## 运行
```bash
pip install -r requirements.txt
python demo.py --weights best.pt --source your_video.mp4
# 使用相机：--source 0
```

复现训练：从上述 DOI 获取 detection_dataset.tar.gz，放到当前目录；依次运行：
```bash
python prepare_archive.py detection_dataset.tar.gz --dest smoke_dataset --smoke
python prepare_pilot_extended.py
python train_pilot.py
python train_extended.py
python evaluate_angles.py --weights runs/extended/weights/best.pt --dataset extended_dataset --out final_demo
```

训练须使用兼容的 CUDA PyTorch 环境。模型及代码按 AGPL-3.0 开源；原始数据及衍生展示图片保留其 CC BY 4.0 署名与许可。详见 LICENSE 及数据 DOI。
