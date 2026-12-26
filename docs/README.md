# GeoMSFNO Code Wiki

本 Wiki 面向需要阅读、修改、复现或扩展本仓库的工程师与研究者，系统说明
**几何条件多尺度傅里叶神经算子（Geometry-conditioned Multi-Scale FNO, GeoMSFNO）**
的工程结构：整体架构、模块职责、关键类与函数、模块间依赖、配置体系与运行方式。

> 一句话概括：用神经算子学习映射
> `(翼型几何 + 来流工况) → (压力场 p, 速度场 u, v)`，在 128×128 规则网格上
> 做 RANS 翼型流场的**代理求解**，并以论文级评估协议（物理口径、规范不变压力、
> 近壁/高频分解、预注册配对统计）给出可复现结论。

---

## 目录

| 章节 | 内容 | 主要涉及文件 |
|---|---|---|
| [01 项目概览](01-overview.md) | 研究背景、任务定义、与原始 FNO 的差异、仓库地图 | `README.md`、`paper/` |
| [02 整体架构](02-architecture.md) | 分层架构、数据流、模块依赖图、设计约定 | 全部包 |
| [03 数据管线](03-data-pipeline.md) | NPZ 格式、文件名解析、SDF、归一化、缓存、划分 | `data/` |
| [04 模型](04-model.md) | 谱卷积、多尺度门控融合、FiLM、局部旁路、基线 | `models/` |
| [05 损失函数](05-losses.md) | 掩码相对 L2、近壁加权、梯度项、连续性项 | `losses/` |
| [06 训练引擎](06-engine.md) | 训练/验证循环、AMP、DDP、断点续训、检查点 | `engine/` |
| [07 评估与指标](07-evaluation.md) | 测试集评估、气动力、规范自由度、机制敏感指标 | `evaluate.py`、`utils/field_metrics.py` |
| [08 可视化](08-visualization.md) | 论文级图表函数清单与输入约定 | `viz/` |
| [09 实验脚本](09-experiments.md) | 消融/基线、门控诊断、预注册判读、核查脚本 | `scripts/` |
| [10 配置与运行时](10-config-runtime.md) | YAML 结构、路径解析、输出目录、产物清单 | `configs/`、`utils/runtime.py` |
| [11 运行方式](11-run-guide.md) | 环境、冒烟、全量、评估、消融、排错 | `deploy/`、`CLOUD_RUN_GUIDE.md` |
| [12 附录：约定与已知问题](12-appendix.md) | 命名约定、口径约定、已发现的代码/数据一致性问题 | 全仓库 |

---

## 快速导航（按角色）

- **只想跑通** → [11 运行方式](11-run-guide.md) 的「冒烟测试」与「全量训练」两节。
- **想改模型结构** → [04 模型](04-model.md) + [10 配置与运行时](10-config-runtime.md) 的 `model` 段开关表。
- **想改损失** → [05 损失函数](05-losses.md)，所有项均有独立开关，注意 `continuity_physical` 的口径差异。
- **想复现论文数字** → [07 评估与指标](07-evaluation.md) + [09 实验脚本](09-experiments.md)，评估口径以 `run_ablation.eval_physical` 与 `evaluate.py` 为准。
- **想换数据集** → [03 数据管线](03-data-pipeline.md) 的「数据契约」一节（6 通道顺序、文件命名规则）。

---

## 仓库顶层结构

```
FNO_Airfoil/
├── train.py              训练入口（argparse + --set 覆盖）
├── evaluate.py           评估入口（指标 + 图表 + 原始数组落盘）
├── configs/              YAML 配置（debug / cloud_full / cloud_p1medium / ablation / eval_*）
├── data/                 NPZ 数据集、SDF、归一化、缓存、DataLoader
├── models/               谱卷积、MSFNO 主模型、U-Net/MLP 基线
├── losses/               组合损失（掩码/近壁/梯度/连续性）
├── engine/               Trainer（训练循环、DDP、AMP、续训）
├── utils/                配置与路径、运行时（输出目录/清单/信号）、分布式、场指标
├── viz/                  论文级绘图函数
├── scripts/              消融、门控诊断、预注册统计、数据核查、辅助分析
├── deploy/               云端部署与运行手册
├── paper/                论文稿、LaTeX 源、实验规格书（未纳入本仓库）
├── results/              已归档的实验结果（变体指标、权重、日志）
└── docs/                 本 Code Wiki
```

> 说明：仓库中**不存在** `outputs/` 目录，它是运行时自动创建的产物根
> （见 [10 配置与运行时](10-config-runtime.md)）。`results/` 是随仓库归档的历史结果，
> 与运行产物是两套东西。
