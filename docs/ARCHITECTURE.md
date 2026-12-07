# 架构说明 / Architecture

作者 / Author: Ruck  
生成时间 / Generated: 2026-07-30

## 科学问题分解 / Scientific decomposition

系统把一个容易混淆的“AI 生成 NFE 材料”命题拆为四个可独立检验的问题：

1. **表型构建：** VASP 结果能否被转化为一致、可追溯的 NFE 证据？
2. **正向代理：** 给定结构，模型能否在独立家族 split 上预测 NFE 档位及相关物性？
3. **逆向提案：** 给定目标档位和骨架约束，模型能否提出不在数据表中的候选？
4. **物理接受：** 候选是否满足 MXene 表面拓扑、低残余力、目标复评和非重复条件？

四个问题由不同模块负责。生成器不负责证明自己的 NFE 性质，预测器不负责证明能量
稳定性，CHGNet 也不负责给出最终电子结构结论。

## 组件边界 / Component boundaries

```mermaid
flowchart TB
    subgraph Data["Data layer / 数据层"]
      E["build_nfe_dataset.py"] --> T["nfe_dataset.csv"]
      E --> S["data/*.vasp"]
      E --> Q["dirty + audit"]
      T --> G["data.py periodic graph cache"]
      S --> G
    end
    subgraph Predictor["Predictor / 预测器"]
      G --> P["PeriodicNFEModel"]
      P --> C["3-class logits"]
      P --> R["heteroscedastic regressions"]
      P --> Z["embedding/OOD"]
    end
    subgraph Generator["Generator / 生成器"]
      T --> TD["surface_generator_data.py"]
      TD --> F["SurfaceAwareTemplateFlow"]
      F --> M["manifold projection"]
    end
    M --> V["surface geometry validator"]
    V --> H["CHGNet fixed-cell relaxation"]
    H --> D["duplicate + OOD + target filter"]
    C --> D
    R --> D
    D --> O["CIF/POSCAR + CSV + run_info"]
    P --> W["Windows batch prediction"]
    O --> W2["Windows 3D preview"]
```

## Windows 输入校验 / Input validation（1.1.1）

Windows 程序导入结构时由 `backend.screen_input_paths` 调用 `src/nfe_model/mxene_validation.py`，
逐个判定是否为 MXene 片层；不合法文件不进入输入列表，`predict_files` 在建图前再判定一次。
判定只依赖元素、真空方向、化学计量、层序与成键，不依赖模型权重。

## 输入规范化 / Input canonicalization（2026-09-15）

所有推理与新缓存都先经过 `src/nfe_model/canonical.py`：原胞约化（超胞折叠）、Niggli 约化、
面内最短基与 γ = 120° 约定、真空轴替换为 30 Å 法向、slab 居中、面内平移规范、原子排序。
`data.py` 的 `structure_to_graph` 是统一入口；`build_periodic_graph(complete_shells=True)`
不再切断同距离配位壳层。1.0 检查点在推理时同样走这条路径（`--no-canonicalize` 可关闭）。

## 预测张量 / Predictor tensors

一个 batch 不是补零密集张量，而是把所有原子与边拼接：

- `z`: `[N_atoms]`，原子序数；
- `node_features`: `[N_atoms, 14]`，元素物性；
- `edge_index`: `[2, N_edges]`；
- `edge_distance`: `[N_edges]`，Å；
- `edge_unit`: `[N_edges, 3]`；
- `batch`: `[N_atoms]`，每个原子所属结构；
- `global_features`: `[N_graphs, 11]`；`model.global_features: 0` 时整块关闭
  （v1.1 配置的默认值：其中 log c 与三个晶胞角在训练集内方差为零，会在其他表示上饱和，
  且 no_global 消融精度更高）；
- `indices`: `[N_graphs]`，数据集行号，用于 DDP 评估去重；
- 分类输出 `[N_graphs, 3]`，另有由 P(high) 与验证集阈值得到的 high-vs-rest 判定；
- 回归均值/对数方差 `[N_graphs, N_targets]`。

消息传递保持旋转等变：标量不随旋转改变，向量通道随笛卡尔旋转同步变化。

### 64 向量通道（192s/64v）低秩机理与 NFE-SVNet 设计（2026-12）

在去重 JMXDB v1.2（12,825 单层，10 项严格 $\mathrm{E}(3)$ 不变目标）上，我们采用 6 层标量–向量等变主干 **NFE-SVNet（192 标量通道 / 64 向量通道）**，并在每条有向边 $(j \to i)$ 上以两端原子标量特征 $[s_j, s_i, \phi(d_{ij})]$ 共同调制方向门控，从而直接分辨不对称 Janus 上下表面与 $T_{\mathrm{fcc}}/T_{\mathrm{hcp}}$ hollow 堆垛差异。

- **为什么 64 维向量足够？** 对无约束 192 向量网络执行五随机种子 $\mathrm{O}(3)$ 不变通道 Gram 矩阵 $G = \sum_i V_i V_i^\top$ 谱分解（[`training/audits/analyze_vector_subspace_svd.py`](../training/audits/analyze_vector_subspace_svd.py)）表明：由于极性 $C_{3v}$ 二维片层以法向表面偶极和三重 hollow 对称性为主，其 Shannon 有效秩从第 1 层 2.9 增长至第 6 层仅 **38.3 ± 5.4**（远低于 64）。推理时投影至训练集前 64 维奇异基可保持 **96.6%** 类别一致率与几乎不变的 Macro F1（0.776 vs 0.777；随机 64 维跌至 0.288）。
- **效率收益**：在 RTX 4070 SUPER（batch 96，1,262 测试结构）上，将向量宽度从 192 压缩至 64 可使同实现前向时延降低 **51.3%**（152.8 → 74.4 ms）、前向显存降低 **52.9%**（249.7 → 117.5 MB）；相对 SchNetPack PaiNN (192v)，总时延降低 **50.6%**、显存降低 **77.2%**（详见 [`models/metadata/v1_2/svd_width_efficiency_v1_2.json`](../models/metadata/v1_2/svd_width_efficiency_v1_2.json)）。
- **与 PaiNN 的互补性**：在相同 10 目标 + 节点自监督下，带 LayerNorm 与 Dropout 正则的 NFE-SVNet 提升了少数类 Low-NFE F1（0.652 vs 0.587）、Macro F1（0.817 vs 0.797）、概率校准 ECE 与跨种子稳定性；无正则 PaiNN 则保留略高的同家族堆垛相关性 $r_{\mathrm{stack}}$（0.605 vs 0.551）与集成 MAE（0.0324 vs 0.0334）。

## 生成状态 / Generator state

每个生成样本包含：

- 固定原子组成和模板角色；
- 分数坐标状态；
- 晶格参数状态；
- 时间 `t`；
- NFE 条件；
- surface generator 的层、表面、氢、锚点和模板坐标；
- classifier-free guidance 的有条件与无条件速度。

ODE 采样后依次执行流形投影、居中、近接触修复、表面拓扑检查、CHGNet、重复检查、
OOD 和目标分类匹配。任何失败都写入 `run_info.json`，不会静默丢弃原因。

## Windows 调用关系 / Windows call graph

```mermaid
sequenceDiagram
    participant U as User
    participant A as app.py
    participant B as backend.py
    participant P as predictor
    participant G as manifold generator
    participant V as 3D preview
    U->>A: drag/select CIF/POSCAR
    A->>B: collect + parse
    B->>P: graph inference + MC dropout
    P-->>A: class, score, uncertainty, OOD
    A->>V: selected Structure
    V-->>U: rotatable atoms/bonds/cell
    U->>A: target class + core + metals
    A->>B: generation request
    B->>G: strict conditional sampling
    G-->>A: stage + percent callback
    G->>P: independent rescoring
    G-->>A: CIF/POSCAR candidates
    A->>V: selected generated structure
```

GUI 后台任务不直接修改 Tk 控件，而是通过回调/事件交还主线程，以避免窗口假死。

## 模型职责关系 / Model responsibilities

- **NFE predictor**：中心化结构、low/medium/high 三分类、多任务回归。
- **surface generator**：条件连续流、表面模板、角色掩码、端点/锚点/OH/层损失。
- **manifold generation**：在 surface generator 权重上加入流形投影和训练集未见金属组合替换；不是重新训练的独立网络。
- **Windows application 1.0**：NFE predictor + Windows 转换后的 manifold generator + 三维预览。

因此 `manifold_generator/best_generator.pt` 与 surface generator 权重主体相同，
其关键差异还包含 manifold generator 推理代码和派生元数据，不能只复制权重而忽略代码。

## 证据状态机 / Evidence state machine

```mermaid
stateDiagram-v2
    [*] --> RawCandidate
    RawCandidate --> Rejected: parse/geometry/surface failure
    RawCandidate --> TopologyValid: deterministic gates pass
    TopologyValid --> Rejected: CHGNet error or force too high
    TopologyValid --> PreRelaxed: fixed-cell relaxation passes
    PreRelaxed --> Rejected: target/OOD/duplicate failure
    PreRelaxed --> MLQualified: strict ML gates pass
    MLQualified --> DFTQueue: candidate exported
    DFTQueue --> DFTRejected: reconstruction/nonconvergence/no NFE
    DFTQueue --> DFTSupported: converged electronic evidence
    DFTSupported --> Experiment: optional synthesis/measurement
```

程序输出止于 `MLQualified/DFTQueue`，不会自动把候选标注为 `DFTSupported`。
