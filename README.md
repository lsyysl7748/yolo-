# YOLOv5s 轻量级茶叶嫩芽检测复现

基于 [Ultralytics YOLOv5 v7.0](https://github.com/ultralytics/yolov5) 的复现代码，针对茶叶嫩芽小目标检测，对 YOLOv5s 做轻量化与注意力机制改进，并保留 A/B/C/D 四组消融配置。

> 本仓库包含代码与模型配置，不包含训练数据集、模型权重和训练日志。数据集需自行准备。

## 改进配置

| 配置 | 结构 / 模块 | 损失函数 | 参数量（约） |
|---|---|---|---|
| `models/yolov5s-a.yaml` | GhostNet 骨干 + Neck 重构 | CIoU | 3.67M |
| `models/yolov5s-b.yaml` | 在 A 基础上加入 CoordAtt | CIoU | 3.74M |
| `models/yolov5s-c.yaml` | 在 B 基础上加入 MSC | CIoU | 3.98M |
| `models/yolov5s-d.yaml` | 在 C 基础上改用 EIoU | EIoU | 4.01M |

主要代码位置：

- `models/common.py`：GhostConv / GhostBottleneck / C3Ghost、CoordAtt、MSC 等模块
- `models/yolo.py`：自定义模块的解析与构建
- `utils/metrics.py`：`bbox_iou` 中加入 EIoU
- `utils/loss.py`：检测框回归损失调用 EIoU（当前文件中为 `EIoU=True`）
- `models/yolov5s-*.yaml`：四组模型配置

注意：`utils/loss.py` 中当前直接调用 `bbox_iou(..., EIoU=True)`。如果训练 A/B/C 配置，需要先将损失切换为 CIoU；训练 D 配置时保持 EIoU。

## 环境

要求 Python 3.8+ 和 PyTorch。推荐先安装依赖：

```bash
pip install -r requirements.txt
```

## 数据集

准备 YOLO 格式数据集，并创建 `data/tea_shoot.yaml`，示例：

```yaml
path: datasets/tea_shoot
train: images/train
val: images/val
test: images/test

nc: 1
names:
  0: shoot
```

具体目录应包含 `images/train`、`images/val`、`images/test` 及对应的 `labels/train`、`labels/val`、`labels/test`。

## 训练

```bash
python train.py --img 640 --batch 16 --epochs 300 --data data/tea_shoot.yaml --cfg models/yolov5s-a.yaml --weights yolov5s.pt
```

训练其他配置时，将 `--cfg` 换成对应的 `models/yolov5s-b.yaml`、`c.yaml` 或 `d.yaml`。

验证与推理：

```bash
python val.py --data data/tea_shoot.yaml --weights runs/train/exp/weights/best.pt --img 640
python detect.py --weights runs/train/exp/weights/best.pt --source path/to/images
```

导出 ONNX：

```bash
python export.py --weights runs/train/exp/weights/best.pt --include onnx
```

## 说明

- 代码基于 YOLOv5 v7.0，遵循原仓库的 AGPL-3.0 许可，见 `LICENSE`。
- 训练日志、数据集图片、标签、权重文件和大体积中间文件未上传。
- 四组配置用于结构消融：GhostNet → 加上 CoordAtt → 加上 MSC → 改用 EIoU。
