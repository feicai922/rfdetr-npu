# RF-DETR Ascend NPU

本仓库是 [RF-DETR](https://github.com/roboflow/rf-detr) 的 **昇腾 NPU 移植版本**。原生 RF-DETR 面向 CPU / NVIDIA CUDA GPU 环境，本工程针对 Ascend NPU 完成训练与推理全链路适配，可直接在昇腾硬件上运行 RF-DETR 目标检测模型。

## 功能特性

- ✅ RF-DETR 检测模型在 Ascend NPU 上训练与推理
- ✅ 通过 `torch_npu.contrib.transfer_to_npu` 透明映射 `cuda` 设备到 NPU，**无需修改模型代码中的 `device="cuda"`**
- ✅ 单卡训练与多卡 HCCL DDP 训练
- ✅ 提供 YOLO 格式数据集训练入口（`train_wind_npu.py`、`train_dxj_npu.py`）
- ✅ Python 3.9 兼容（上游要求 3.10+，本工程已做兼容适配）
- ✅ `transformers` 4.x 兼容（上游要求 5.x+）

## 已验证环境

| 依赖 | 版本 |
| --- | --- |
| Python | 3.9.23 |
| PyTorch | 2.4.0 |
| torchvision | 0.19.0 |
| torch-npu | 2.4.0.post4 |
| PyTorch Lightning | 2.6.0 |
| transformers | 4.57.6 |

## 目录结构

```
.
├── src/rfdetr/              # RF-DETR 核心代码 + NPU 兼容改造
├── configs/                 # 模型配置文件
├── train_wind_npu.py        # 风电/电线架类 YOLO 数据集训练入口
├── train_dxj_npu.py         # 电力杆类 YOLO 数据集训练入口
├── requirements.txt         # Python 依赖清单
└── output/                  # 训练输出目录
```

## 环境准备

### 第一步：安装 Ascend 驱动与 CANN

请先在机器上安装与硬件、操作系统匹配的 Ascend 驱动、固件和 CANN Toolkit。安装完成后确认 NPU 可见：

```bash
npu-smi info
```

加载 CANN 环境变量（根据你的实际安装路径修改）：

```bash
# 常见路径一
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 常见路径二
source $HOME/Ascend/ascend-toolkit/set_env.sh
```

### 第二步：创建 Conda 环境

```bash
conda create -n rfdetr_npu python=3.9 -y
conda activate rfdetr_npu
```

### 第三步：安装 PyTorch + NPU 依赖

`torch`、`torchvision` 和 `torch-npu` **必须与 CANN 版本匹配**。当前已验证组合：

```bash
pip install torch==2.4.0 torchvision==0.19.0
pip install torch-npu==2.4.0.post4
```

> ⚠️ 如果 PyPI 无法直接获取对应架构的 wheel，请从 [昇腾官方发布页](https://gitee.com/ascend/pytorch/releases) 下载匹配 Python 版本、架构和 CANN 版本的 wheel 后手动安装：
>
> ```bash
> pip install /path/to/torch-2.4.0-*.whl
> pip install /path/to/torch_npu-2.4.0.post4-*.whl
> ```

### 第四步：安装工程依赖

```bash
pip install -r requirements.txt
```

### 第五步：设置 Python 路径

由于 `pyproject.toml` 声明 `requires-python >= 3.10`，而我们使用 Python 3.9，推荐通过 `PYTHONPATH` 直接使用源码：

```bash
export PYTHONPATH=$PWD/src:$PYTHONPATH
```

> 如果你使用 Python 3.10+ 环境，也可以 `pip install -e .` 以 editable 模式安装。

### 第六步：验证环境

```bash
python - <<'PY'
import torch
import torch_npu
import torch_npu.contrib.transfer_to_npu

print("torch:", torch.__version__)
print("torch_npu:", torch_npu.__version__)
x = torch.ones(2, 3).cuda()
print(x.device, x.sum())  # 应显示 NPU 设备
PY
```

**正常输出示例：**

```
torch: 2.4.0
torch_npu: 2.4.0.post4
npu:0 6.0
```

## 数据集格式

训练脚本使用 **YOLO 格式**数据集，目录结构如下：

```
dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
└── valid/
    ├── images/
    └── labels/
```

**`data.yaml` 示例：**

```yaml
# 字典形式
names:
  0: target

# 或列表形式
names:
  - target
```

**标签文件**（标准 YOLO txt 格式）：

```
class_id x_center y_center width height
```

坐标为相对归一化值，类别 ID 从 0 开始且连续。

## 预训练模型（推荐微调）

RF-DETR 提供了在 COCO 数据集上预训练的模型权重，**推荐使用预训练权重进行微调**，而不是从头训练。首次使用时会自动从 Google Cloud Storage 下载并缓存到 `~/.roboflow/models/`。

| 模型 | 权重文件 | 默认分辨率 | 适用场景 |
| --- | --- | --- | --- |
| RFDETR-Nano | `rf-detr-nano.pth` | 384 | 边缘部署，速度优先 |
| RFDETR-Small | `rf-detr-small.pth` | 512 | 轻量场景 |
| RFDETR-Medium | `rf-detr-medium.pth` | 576 | 均衡选择 |
| RFDETR-Base | `rf-detr-base.pth` | 560 | 通用检测 |
| **RFDETR-Large** | `rf-detr-large-2026.pth` | **704** | **精度优先（默认）** |

> 💡 **不传 `--pretrain-weights` 参数即默认使用 COCO 预训练权重微调**，无需额外配置。

### 微调示例

```bash
# 使用 COCO 预训练权重微调（推荐，省略 --pretrain-weights 即可）
python train_wind_npu.py \
  --dataset-dir /path/to/your/wind_dataset \
  --output-dir output/rfdetr_npu_wind_finetune \
  --device-id 0 \
  --devices 1 \
  --resolution 704 \
  --epochs 100 \
  --batch-size 4 \
  --grad-accum-steps 32

# 使用本地已有的 checkpoint 继续训练
python train_wind_npu.py \
  --dataset-dir /path/to/your/wind_dataset \
  --output-dir output/rfdetr_npu_wind_resume \
  --device-id 0 \
  --devices 1 \
  --pretrain-weights /path/to/checkpoint_best_regular.pth
```

> ⚠️ 如果网络无法访问 Google Cloud Storage，可以手动下载权重文件后通过 `--pretrain-weights /path/to/rf-detr-large-2026.pth` 指定本地路径。

## 快速开始

### 环境准备脚本

每次开始训练前，确保已加载 CANN 环境并激活 conda：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
conda activate rfdetr_npu
export PYTHONPATH=$PWD/src:$PYTHONPATH
```

### Smoke Test（环境验证）

先跑一个 batch，确认环境、数据集和 NPU 调用链路正常：

```bash
python train_wind_npu.py \
  --dataset-dir /path/to/your/wind_dataset \
  --device-id 0 \
  --devices 1 \
  --smoke
```

看到输出 **`SMOKE_OK`** 即表示基本链路可用。

### 单卡训练示例

风力涡轮数据集入口
```bash
python train_wind_npu.py \
  --dataset-dir /path/to/your/wind_dataset \
  --output-dir output/rfdetr_npu_wind \
  --device-id 0 \
  --devices 1 \
  --resolution 640 \
  --epochs 300 \
  --batch-size 8 \
  --grad-accum-steps 16 \
  --num-workers 4
```

电线架数据集入口：

```bash
python train_dxj_npu.py \
  --dataset-dir /path/to/your/powerpole_dataset \
  --output-dir output/rfdetr_npu_powerpole \
  --device-id 0 \
  --devices 1 \
  --resolution 640 \
  --epochs 300 \
  --batch-size 8 \
  --grad-accum-steps 16 \
  --num-workers 4
```
如果要训练其他yolo格式的数据集，建议复制一份此代码，按照数据集格式要求确保数据集格式正确，**不需要修改configs下面的yaml文件**。
### 多卡 HCCL DDP 训练

```bash
python train_wind_npu.py \
  --dataset-dir /path/to/your/wind_dataset \
  --output-dir output/rfdetr_npu_wind_ddp \
  --device-id 0,1 \
  --devices 2 \
  --master-addr 127.0.0.1 \
  --master-port 29671 \
  --hccl-if-base-port 47000 \
  --resolution 640 \
  --epochs 300 \
  --batch-size 8 \
  --grad-accum-steps 16
```

> `--device-id` 会写入 `ASCEND_RT_VISIBLE_DEVICES`。多卡训练时 `--devices` 需与可见 NPU 数量一致。

## 训练参数

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--dataset-dir` | YOLO 数据集根目录 | — |
| `--output-dir` | checkpoint、日志输出目录 | — |
| `--device-id` | NPU 设备 ID，如 `2` 或 `0,1` | `2` |
| `--devices` | 使用的 NPU 设备数量 | `1` |
| `--resolution` | 输入分辨率（需被 32 整除） | `640` |
| `--epochs` | 训练轮数 | `300` |
| `--batch-size` | 单步 batch size | `8` |
| `--grad-accum-steps` | 梯度累积步数 | `16` |
| `--num-workers` | DataLoader worker 数量 | `4` |
| `--lr` | 主学习率 | `1e-4` |
| `--lr-encoder` | backbone/encoder 学习率 | `1.5e-4` |
| `--pretrain-weights` | 预训练权重路径或模型名，省略则使用 COCO 预训练 | 省略即用预训练 |
| `--tensorboard` | 启用 TensorBoard 日志 | `False` |
| `--smoke` | 只跑一个 batch 验证环境 | `False` |

## 推理示例

训练完成后，使用 `output_dir` 下的 `checkpoint_best_regular.pth` 进行推理：

推理代码可参考此项目：
[detect-speedup](https://gitee.com/baboon-wood/detect-speedup)

## 输出文件

训练输出通常包含：

```
output/your_run/
├── checkpoint_best_regular.pth   # 推荐用于推理和微调
├── checkpoint_*.ckpt             # 训练中间检查点
├── last.ckpt                     # Lightning 最后训练状态，可恢复训练
└── metrics.csv                   # 训练和验证指标
```

## NPU 适配技术说明

本工程的 NPU 适配策略是 **最小侵入式改造**，核心思路：

1. **库代码保持干净**：`src/rfdetr/` 内部没有任何 `npu`、`ascend`、`torch_npu` 关键字
2. **NPU 逻辑集中在入口脚本**：`train_wind_npu.py` 和 `train_dxj_npu.py` 负责所有 NPU 相关设置
3. **透明设备映射**：`torch_npu.contrib.transfer_to_npu` 自动将所有 `.cuda()` 调用重定向到 NPU
4. **HCCL 通信后端**：多卡训练使用 HCCL 替代 NCCL
5. **FP32 精度**：默认禁用混合精度，NPU 上 AMP 行为与 CUDA 不同

### 主要改造内容

| 改造项 | 说明 |
| --- | --- |
| `from __future__ import annotations` | Python 3.9 兼容性（16 个文件） |
| `typing_extensions.TypeAlias` | 替代 `typing.TypeAlias`（3.10+） |
| 移除 `dataclass(slots=True)` | `slots` 需 Python 3.10+ |
| `transformers` 兼容适配 | 适配 4.x API（`BackboneMixin` 导入路径、`_init_transformers_backbone` 参数） |
| `get_device_capability` 补丁 | `transfer_to_npu` 未实现，Lightning CUDA 加速器会查询此函数 |

## 常见问题

### `import torch_npu` 失败

检查三点：

1. 是否激活了 `rfdetr_npu` conda 环境
2. 是否安装了与 CANN 版本匹配的 `torch-npu` wheel
3. 是否执行了 `source .../ascend-toolkit/set_env.sh`

### `torch.ones(...).cuda()` 没有进入 NPU

确认代码中已导入：

```python
import torch_npu
import torch_npu.contrib.transfer_to_npu
```

训练脚本已内置该导入，普通用户无需额外修改。

### 多卡训练通信异常

检查：

- `ASCEND_RT_VISIBLE_DEVICES`（`--device-id`）是否与 `--devices` 数量一致
- `MASTER_PORT` 是否被占用
- `HCCL_IF_BASE_PORT` 是否与其他任务冲突
- CANN、驱动、固件、`torch-npu` 版本是否匹配

### 分辨率报错

`RFDETRLarge` 输入分辨率需要被 32 整除。推荐从 `640` 开始调试。

## License

本工程基于 RF-DETR 改造，原始项目版权归 Roboflow, Inc. 所有，并遵循仓库中的 `LICENSE` 文件（Apache License 2.0）。
