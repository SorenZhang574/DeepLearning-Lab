# DeepLearning-Lab

在 PyTorch 中逐模块实现并验证深度学习模型。每个核心模块先推导公式、标注 Tensor Shape 和约定接口，再编写测试、实现和核对结果。完整项目会记录损失曲线、验证指标、参数量、训练耗时和 GPU 峰值显存，并保存与模型有关的可视化结果。

## 开发环境

目标设备为 NVIDIA GeForce RTX 4060 Laptop GPU（8 GB）。开发从小模型、FP32 和小批量开始。采用独立 Conda 环境 `dl-learning`，依赖为 Python 3.11、PyTorch 2.10.0 和 TorchVision 0.25.0。

在全新环境中，从仓库根目录运行以下命令。WSL2 使用 Linux 版 PyTorch wheel，GPU 由 Windows 宿主机驱动提供。`cu126` 指 PyTorch 构建使用的 CUDA Runtime，`nvcc --version` 则显示本机 CUDA Toolkit 的编译器版本。[PyTorch 官方安装命令](https://pytorch.org/get-started/previous-versions/#v2100) · [NVIDIA CUDA on WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

```bash
conda create -n dl-learning python=3.11 pip
conda activate dl-learning
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu126
```

在只能使用 CPU 的机器上，从全新环境安装时，将最后一条命令的索引地址换为 `https://download.pytorch.org/whl/cpu`。

安装后，可用下面的命令查看构建版本和 CUDA 可用性。GPU 路径预期打印 `True`，并在下一行显示设备名称。

```bash
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 学习目录

| 目录 | 实践内容 |
| --- | --- |
| `00-PyTorch-Basics/` | Tensor、Autograd、训练与评估、Checkpoint，以及 MNIST 或 FashionMNIST CNN |
| `01-Transformer/` | 从 Scaled Dot-Product Attention 开始逐步实现 Transformer，再训练字符级 Mini-GPT |
| `02-Vision-Transformer/` | 复用 Transformer Encoder 实现 ViT-CIFAR10，对比 Patch Size、Depth、Attention Heads 和 Pooling |
| `03-Diffusion/` | 从 MNIST-DDPM 学习加噪与采样，再扩展到 CIFAR-10 |
| `04-Advanced/` | 视觉预训练、Latent Diffusion、DiT 和 Flow Matching |
| `docs/learning_notes/` | 数学推导、Tensor Shape 和实现笔记 |
| `docs/experiment_logs/` | 实验配置、指标、消融结果和分析 |

当前仓库包含开发环境说明和项目骨架。下载的数据集存放在仓库根目录的 `datasets/` 中，训练产物存放在各项目的 `runs/` 和 `checkpoints/` 中。
