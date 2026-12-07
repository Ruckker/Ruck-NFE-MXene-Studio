# 从零学习与代码导读 / Step-by-Step Learning Guide

作者 / Author: Ruck  
更新时间 / Updated: 2026-12-07

本指南专为希望系统学习**二维材料近自由电子态（NFE）物理、等变图神经网络、受约束条件流匹配生成与第一性原理闭环验证**的研究生与研究者编写。你可以按以下 6 个模块由浅入深阅读源码并运行对应检验脚本。

This guide walks students and researchers through the full forward–inverse workflow—from 2D Janus MXene DFT physics and leakage-free data curation to compact $\mathrm{O}(3)$-equivariant learning, Gram-SVD rank analysis, surface-constrained flow matching, adaptive conformal uncertainty quantification, and first-principles validation.

---

## 模块 1：二维 Janus MXene NFE 物理与 VASP 计算设置 / Physics & VASP Setup

**学习目标**：理解为什么单侧 OH/$T$ 极性 Janus MXene 可以维持真空悬浮电子态，以及如何在 VASP 中正确计算二维单层的功函数、偶极修正与 $\Gamma$ 点分波电荷密度（`PARCHG`）。

- 阅读目录：[`../vasp_input_sh/README.md`](../vasp_input_sh/README.md)
- 高通量固定 $c$ 轴弛豫与静态能带脚本：
  - [`../vasp_input_sh/Relax/bash-relax.sh`](../vasp_input_sh/Relax/bash-relax.sh)
  - [`../vasp_input_sh/Static＆Band/bash-static.sh`](../vasp_input_sh/Static＆Band/bash-static.sh)
- 固定 $c$ 轴 `OPTCELL` 补丁与多物理精细验证模板：
  - [`../vasp_input_sh/validation_templates/constr_cell_relax_patch_guide.md`](../vasp_input_sh/validation_templates/constr_cell_relax_patch_guide.md)
  - [`../vasp_input_sh/validation_templates/`](../vasp_input_sh/validation_templates/)（涵盖偶极修正弛豫/静态、$\Gamma$-`PARCHG`、HSE06、非共线 SOC Rashba、$2\times 1$ FM/AFM + DFT+$U$、$\Gamma$ 点声子）。

**三条核心物理规律（JMXDB 12,825 唯一单层统计，详见 [`../models/metadata/v1_2/jmxdb_v1_2_summary.json`](../models/metadata/v1_2/jmxdb_v1_2_summary.json)）**：
1. **单侧 OH/$T$ 偶极激活**：金属内核自由电子屏蔽两侧静电势，只需一侧羟基化（OH/$T$ 高 NFE 占比 65.2%，贡献全库 89.7% 高 NFE 样本），无需对称双面 OH/OH。
2. **Hollow 位点堆垛开关**：$T_{\mathrm{fcc}}$（对侧金属上方）相对 $T_{\mathrm{hcp}}$（核心 X 上方）在能量和 NFE 出现率上同时占优；64.7% 的含 OH 多堆垛家族仅改变 hollow 堆垛即可切换 NFE 档位。
3. **磁性 $3d$ 体系的 Stoner 交换清带**：Cr/V 的自旋极化劈裂局域 $3d$ 能带，将竞争 $d$ 态移离 $E_{\mathrm{F}}$，固定化学配对下含 OH 体系高 NFE 占比中位提升 +22.5 个百分点。

---

## 模块 2：数据抽取、$C_{2x}$ 去重与无泄漏划分 / Data Curation & Leakage-Free Splits

**学习目标**：掌握如何避免二维材料机器学习中最常见的三类陷阱：（1）PROCAR 自旋块错位；（2）$180^\circ$ 上下翻转等价重复样本；（3）同组成不同堆垛跨 train/test 泄漏。

- 关键代码与文档：
  - 原始 VASP 提取器（含自旋块修复）：[`../data_tools/build_nfe_dataset.py`](../data_tools/build_nfe_dataset.py)
  - JMXDB v1.2 去重、3D 堆垛核验与严格 $\mathrm{E}(3)$ 不变特征整理：[`../data_tools/curate_jmxdb_v1_2.py`](../data_tools/curate_jmxdb_v1_2.py)
  - 数据字典与演变记录：[`DATASET.md`](DATASET.md)、[`../data/DATA_DICTIONARY.md`](../data/DATA_DICTIONARY.md)
- 实践命令：
  ```bash
  python data_tools/curate_jmxdb_v1_2.py \
    --input data/full_v1_1/nfe_dataset.csv \
    --output data/full_v1_2/JMXDB_12825_v1.2.csv \
    --structure-root data/full_v1_1 \
    --summary models/metadata/v1_2/local_curation_check.json
  ```

---

## 模块 3：规范周期图与紧凑等变多任务网络（NFE-SVNet）/ Canonical Graphs & NFE-SVNet

**学习目标**：理解周期等变图网络如何做到真空厚度、晶胞角、超胞扩展与刚体旋转/翻转严格不变，以及节点级自监督学习（15% 原子掩码 + 3D 坐标去噪）如何消除 10 目标联合训练的负迁移。

- 推荐按顺序阅读：
  1. [`../src/nfe_model/canonical.py`](../src/nfe_model/canonical.py)：原胞约化、$\gamma = 120^\circ$、$c = 30.0\text{ \AA}$ 居中与规范排序。
  2. [`../src/nfe_model/data.py`](../src/nfe_model/data.py)：完整等距配位壳层建图（`complete_shells=True`）与 `REGRESSION_TARGETS_V1_2`（10 项严格 $\mathrm{E}(3)$ 不变目标）。
  3. [`../src/nfe_model/model.py`](../src/nfe_model/model.py)：6 层 `192s/64v` 标量–向量等变交互块、端点条件化边消息、残差 LayerNorm 与 $\mathrm{E}(3)$ 不变读出。
  4. [`../src/nfe_model/train.py`](../src/nfe_model/train.py) 与 [`../training/configs/nfe_svnet_v1_2.yaml`](../training/configs/nfe_svnet_v1_2.yaml)：异方差回归损失、两阶段 SSL 退火与温度校准。
  5. [`../tests/test_invariance.py`](../tests/test_invariance.py) 与 [`../tests/test_v1_2_invariants.py`](../tests/test_v1_2_invariants.py)：直接验证旋转、反射、平移、超胞与目标不变性。

---

## 模块 4：为什么选择 64 维向量通道？Gram-SVD 秩与 GPU 效率 / Why 64 Vectors?

**学习目标**：学习如何用无监督谱分析诊断等变神经网络的真实方向自由度，而非盲目堆宽通道数。

- 核心脚本：
  - 逐层 $\mathrm{O}(3)$ 不变通道 Gram 矩阵 $G = \sum_i V_i V_i^\top$ 特征谱与实时子空间投影：[`../training/audits/analyze_vector_subspace_svd.py`](../training/audits/analyze_vector_subspace_svd.py)
  - 同实现 GPU 推理时延与前向显存开销剖析：[`../training/audits/profile_gpu_efficiency.py`](../training/audits/profile_gpu_efficiency.py)
  - 对应已测数据：[`../models/metadata/v1_2/svd_width_efficiency_v1_2.json`](../models/metadata/v1_2/svd_width_efficiency_v1_2.json)
- 关键结论：极性 $C_{3v}$ 二维片层的有效秩在第 6 层仅为 `38.3 ± 5.4`（远低于 64）；在 192v 模型上实时投影到前 64 维训练基可保持 96.6% 类别一致率（Macro F1 0.776 vs 0.777；随机 64 维跌至 0.288），且将向量宽度从 192 压缩至 64 可使同实现推理耗时降低 **51.3%**、前向显存降低 **52.9%**（相对 SchNetPack PaiNN 显存降低 **77.2%**）。

---

## 模块 5：表面受约束逆向生成、强几何基线与自适应共形 UQ / Inverse Design & Conformal UQ

**学习目标**：理解受约束二维表面流形上“离散拓扑检索 + 连续几何精修”的分工，以及为什么必须将生成模型与简单成分晶格缩放、变胞 MLIP 及不确定性校准一起评估。

- 关键代码：
  - 表面模板流匹配与时间条件：[`../src/nfe_model/surface_generator.py`](../src/nfe_model/surface_generator.py)、[`../src/nfe_model/surface_geometry.py`](../src/nfe_model/surface_geometry.py)
  - 流形投影、未见金属替换与门控流水线：[`../src/nfe_model/manifold_generation.py`](../src/nfe_model/manifold_generation.py)、[`../src/nfe_model/strict_generation.py`](../src/nfe_model/strict_generation.py)
  - 强几何对照（`Comp.-a Ridge / MLP` 与固定 $c$ 轴 `XY-Cell CHGNet`）：[`../training/audits/benchmark_generator_lattice_baselines.py`](../training/audits/benchmark_generator_lattice_baselines.py)
  - 五随机种子集成自适应分裂共形 UQ：[`../training/audits/adaptive_conformal_uq.py`](../training/audits/adaptive_conformal_uq.py)

---

## 模块 6：单元测试与最小可运行验证 / Run Tests Locally

无需下载大型模型或 VASP 数据，即可在克隆仓库并安装依赖后直接运行全套单元测试，验证图构建、不变性、MXene 几何校验、JMXDB v1.2 去重、Gram-SVD 与自适应共形 UQ 逻辑：

```bash
python -m pip install -e .
python -m unittest discover -s tests
```

完整 12,825 单层数据、五随机种子权重与全部第一性原理验证结果汇总位于 [`../models/metadata/v1_2/`](../models/metadata/v1_2/)，大型二进制归档分发状态见 [`DOWNLOADS.md`](DOWNLOADS.md)。
