# 01 项目概览

## 1.1 研究任务

本项目实现一个**神经算子（Neural Operator）**，把翼型绕流的 RANS 求解过程
压缩成一次前向推理：

$$
\mathcal{G}_\theta:\ (\text{翼型几何},\ \text{来流工况}) \longrightarrow (p,\ u,\ v) \in \mathbb{R}^{3\times 128\times 128}
$$

- **输入**：几何掩码、到壁面距离（SDF）、来流速度分量、剪切参数、归一化坐标网格
- **输出**：压力场 $p$ 与速度分量 $u,\ v$
- **训练目标**：只在流体域（`mask == 0`）上做相对 $L_2$ 回归，并叠加梯度/连续性软约束
- **评测重点**：`dataset/test` 是 **30 种训练中未出现的翼型**（几何 OOD），
  用于检验对未见几何的泛化——这是本工作的核心主张之一

## 1.2 数据契约（最重要的一条）

所有上游/下游代码都依赖这个契约，改动数据必须同步改动 `data/dataset.py`：

```
dataset/
├── train/reg/*.npz       {airfoil}_{Ux*100}_{Uy*100}.npz
├── train/shear/*.npz     {airfoil}_{Gamma*100}_{Ux*100}_{Uy*100}.npz
└── test/*.npz            与 train/reg 同名规则，但翼型集合与 train 不相交
```

每个 `.npz` 只有一个键 `"a"`，形状 `(6, 128, 128)`、`float64`：

| 通道 | 常量名 | 物理含义 | 说明 |
|---|---|---|---|
| `ch0` | `U_field` | 来流 x 方向速度 $U_x$ | 流体域近似常数，固体内为 0 |
| `ch1` | `AoA_field` | 来流 y 方向速度 $U_y$ | **历史命名，实际不是攻角** |
| `ch2` | `mask` | 几何掩码 | `1`=翼型固体，`0`=流体，约占 1% 像素 |
| `ch3` | `p` | 压力（表压） | 基准任意，属规范自由度 |
| `ch4` | `u` | x 方向速度 | |
| `ch5` | `v` | y 方向速度 | |

> **命名陷阱**：`AoA_field` / `velocity` / `aoa` 这些键名是历史遗留，
> 物理含义是**速度分量**而非攻角/速度大小。真实工况量由
> `parse_filename()` 派生出 `speed = hypot(Ux,Uy)` 与
> `alpha_deg = atan2(Uy,Ux)`。
> 详见 [03 数据管线 §3.2](03-data-pipeline.md#32-文件名解析-parse_filename)。

模型实际张量：

```
X : (7, H, W) = [mask, sdf, U_field, AoA_field, shear_field, coord_x, coord_y]
Y : (3, H, W) = [p, u, v]
cond : (3,)   = 标准化后的 (U_field, AoA_field, shear_field)，供 FiLM 使用
```

## 1.3 与原始 FNO 的差异

对照 Li et al. (ICLR 2021) 的 FNO，本工作的六处改动**全部带配置开关**，可单独关闭做消融：

| 维度 | 原始 FNO | GeoMSFNO | 开关 | 实现位置 |
|---|---|---|---|---|
| 谱分支 | 单一模态截断 | 3 个不同截断的谱分支并行 + 门控融合 | `model.use_multiscale`、`model.fusion_mode` | [spectral.py](file:///d:/FNO_Airfoil/models/spectral.py) |
| 局部细节 | 仅 $1\times1$ 卷积 $W$ | 并行轻量残差 CNN 旁路 | `model.use_local_bypass` | [msfno.py](file:///d:/FNO_Airfoil/models/msfno.py#L28-L41) |
| 工况注入 | 常数场拼接 | FiLM 逐块特征调制 | `model.use_film` | [msfno.py](file:///d:/FNO_Airfoil/models/msfno.py#L44-L56) |
| 几何编码 | 坐标网格 | mask + SDF + 坐标 | `model.use_sdf`、`model.use_coord` | [dataset.py](file:///d:/FNO_Airfoil/data/dataset.py#L92-L103) |
| 非线性 | ReLU | GELU | 固定 | `MSFNOBlock.act` |
| 损失 | 相对 $L_2$ | 掩码 L2 + 近壁加权 + 梯度 + 连续性 | `loss.*` | [losses.py](file:///d:/FNO_Airfoil/losses/losses.py) |

每层的计算图：

$$
x \leftarrow \mathrm{GELU}\Big(\mathrm{FiLM}\big(\underbrace{\mathrm{Spectral}(x)}_{\text{多尺度谱支}} + \underbrace{\mathrm{Local}(x)}_{\text{CNN 旁路}} + \underbrace{W x}_{\text{1×1 卷积}}\big)\Big)
$$

## 1.4 关键数字（seed 0，权威归档）

来自 [table5_provenance.csv](file:///d:/FNO_Airfoil/results/variant/table5_provenance.csv) 与
[seed0_full/metrics.json](file:///d:/FNO_Airfoil/results/variant/seed0_full/metrics.json)：

| 指标 | 值 | 口径 |
|---|---|---|
| 参数量 | 74.80 M | 复数权重按 1 个元素计 |
| 测试 overall 相对 $L_2$ | 0.194 | $p,u,v$ 三者逐样本误差的均值 |
| $p$ 原始相对 $L_2$（mean） | 0.477 | 受压力规范自由度污染 |
| $p$ 中心化相对 $L_2$（mean） | 0.140 | 逐样本去流体域均值后，**规范不变** |
| $u$ / $v$ 相对 $L_2$（mean） | 0.032 / 0.074 | |
| 最优验证误差 | 0.199（epoch 5，1-based） | `best.pth` 选择依据 |

> **为什么必须区分 0.477 与 0.140**：不可压 RANS 的压力是表压，基准可任意。
> 逐样本压力均值与任何工况参数几乎不相关（|corr|<0.15），是**不可学习的规范自由度**，
> 会主导原始相对 $L_2$。因此跨模型比较一律使用中心化口径（见 [07 评估与指标](07-evaluation.md#74-压力规范自由度分析)）。
> 这是评估中容易混淆的口径陷阱，`run_ablation.py` 对所有变体**对称**报告两套数字。

## 1.5 仓库角色划分

| 角色 | 该读什么 | 关键入口 |
|---|---|---|
| 使用者（复现论文） | [11 运行方式](11-run-guide.md) | `train.py` → `evaluate.py` |
| 模型研究者 | [04 模型](04-model.md) | `models/msfno.py::MSFNO` |
| 数据处理 | [03 数据管线](03-data-pipeline.md) | `data/dataset.py::build_dataloaders` |
| 实验编排 | [09 实验脚本](09-experiments.md) | `scripts/run_ablation.py` |
| 论文数据溯源 | [07 评估与指标](07-evaluation.md) | `results/variant/table5_provenance.csv` |

## 1.6 术语表

| 术语 | 含义 |
|---|---|
| **FNO** | Fourier Neural Operator，在频域做线性变换的神经算子 |
| **modes / 截断模态** | FFT 后保留的低频分量个数 $(m_1,m_2)$ |
| **SDF** | Signed Distance Field，流体域为正、固体域为负（单位：像素） |
| **FiLM** | Feature-wise Linear Modulation，$x \mapsto x(1+\gamma)+\beta$，$\gamma,\beta$ 由条件向量生成 |
| **gate / 门控** | 多分支输出的逐位置加权系数，经 softmax 归一 |
| **OOD** | Out-of-Distribution，此处指未见翼型 |
| **gauge / 规范自由度** | 压力的任意常数基准；去除它即「规范固定」 |
| **近壁带** | 到固体距离 $\le d_\text{near}$（默认 5 px）的流体点 |
| **变体（variant）** | 一组配置覆盖，如 `wo_multiscale`、`fusion_uniform` |
| **best.pth** | 验证集最优权重，所有评估一律用它（而非最后一个 epoch） |
