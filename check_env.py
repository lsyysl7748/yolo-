# -*- coding: utf-8 -*-
"""环境自检 —— 一次看清 Python / 依赖 / GPU / YOLOv5 项目 / 补丁状态

用法（在 D:\\yolov5 下）：
    .\\py.bat check_env.py
"""
import importlib.metadata as md
import os
import platform
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
issues, warns, oks = [], [], []


def sec(t):
    print("\n" + "=" * 66)
    print(f"  {t}")
    print("=" * 66)


# ---------------------------------------------------------------- 1
sec("1. Python 与 conda 环境")
print(f"  解释器路径 : {sys.executable}")
print(f"  Python     : {sys.version.split()[0]}  ({platform.architecture()[0]})")
print(f"  操作系统   : {platform.platform()}")
print(f"  环境前缀   : {sys.prefix}")
shell_env = os.environ.get("CONDA_DEFAULT_ENV")
shell_pfx = os.environ.get("CONDA_PREFIX")
print(f"  shell 里激活 : {shell_env or '(无)'}")
_norm = lambda p: os.path.normcase(os.path.abspath(p))
if shell_pfx and _norm(shell_pfx) != _norm(sys.prefix):
    print(f"  实际解释器   : {sys.prefix}")
    print("  → 两者不同属正常：py.bat / 绝对路径不依赖 conda activate，")
    print("    以「实际解释器」为准。")
else:
    print(f"  实际环境     : {sys.prefix}")
if sys.version_info >= (3, 12):
    warns.append(f"Python {sys.version.split()[0]} 较新，YOLOv5 v7 官方只测到 3.11 左右")

# ---------------------------------------------------------------- 2
sec("2. 关键依赖")
PKGS = [
    ("torch", "torch"), ("torchvision", "torchvision"), ("numpy", "numpy"),
    ("opencv-python", "cv2"), ("matplotlib", "matplotlib"), ("pandas", "pandas"),
    ("PyYAML", "yaml"), ("scipy", "scipy"), ("seaborn", "seaborn"),
    ("tqdm", "tqdm"), ("psutil", "psutil"), ("requests", "requests"),
    ("ultralytics", "ultralytics"), ("onnx", "onnx"), ("onnxruntime", "onnxruntime"),
]
missing = []
for dist, mod in PKGS:
    try:
        ver = md.version(dist)
    except md.PackageNotFoundError:
        ver = None
    try:
        __import__(mod)
        imp = "OK"
    except Exception as e:
        imp = f"导入失败({type(e).__name__})"
    if ver is None:
        missing.append(dist)
        print(f"  {dist:<16} {'—':<12}  {imp}")
    else:
        flag = "" if imp == "OK" else "  ←"
        print(f"  {dist:<16} {ver:<12}  {imp}{flag}")
if missing:
    warns.append("未安装：" + ", ".join(missing))

try:
    npv = md.version("numpy")
    if int(npv.split(".")[0]) >= 2:
        warns.append(f"numpy {npv} 是 2.x，YOLOv5 v7 部分代码按 1.x 写，可能有零星报错")
except Exception:
    pass

# ---------------------------------------------------------------- 3
sec("3. GPU / CUDA")
try:
    import torch
    print(f"  torch        : {torch.__version__}")
    print(f"  编译用 CUDA  : {torch.version.cuda}")
    print(f"  cuDNN        : {torch.backends.cudnn.version()}")
    avail = torch.cuda.is_available()
    print(f"  CUDA 可用    : {avail}")
    if avail:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}        : {p.name}  {p.total_memory/2**30:.1f} GB  "
                  f"sm_{p.major}{p.minor}")
        oks.append("GPU 可用")
    else:
        issues.append("CUDA 不可用，只能 CPU 训练")
except Exception as e:
    issues.append(f"torch 异常：{e}")

# ---------------------------------------------------------------- 4
sec("4. YOLOv5 项目文件")
must = ["train.py", "detect.py", "val.py", "export.py",
        "models/common.py", "models/yolo.py", "utils/general.py",
        "utils/loss.py", "utils/metrics.py", "utils/augmentations.py"]
miss = []
for f in must:
    p = REPO / f
    ok = p.exists()
    print(f"  {f:<26}{'存在' if ok else '缺失 ←'}")
    if not ok:
        miss.append(f)
if miss:
    issues.append("项目文件缺失：" + ", ".join(miss))
else:
    oks.append("项目文件完整")

# ---------------------------------------------------------------- 5
sec("5. torch.load 补丁状态（torch>=2.6 必需）")
TARGETS = ["hubconf.py", "train.py", "utils/general.py", "models/experimental.py"]
total = 0
for rel in TARGETS:
    p = REPO / rel
    if not p.exists():
        continue
    try:
        n = p.read_text(encoding="utf-8", errors="replace").count("weights_only=False")
    except Exception:
        n = 0
    total += n
    print(f"  {rel:<26}weights_only=False × {n}")
if total >= 5:
    oks.append(f"torch.load 补丁已打（{total} 处）")
else:
    issues.append(f"torch.load 补丁不足（{total}/5 处），加载 .pt 会报 UnpicklingError")

# ---------------------------------------------------------------- 6
sec("6. 结论")
for x in oks:
    print(f"  [OK]   {x}")
for x in warns:
    print(f"  [注意] {x}")
for x in issues:
    print(f"  [问题] {x}")
if not issues:
    print("\n  环境可用，可以开始跑 YOLOv5。")
else:
    print(f"\n  有 {len(issues)} 个问题需要处理。")
