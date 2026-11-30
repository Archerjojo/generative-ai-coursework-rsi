# 生成式人工智能大作业：反馈驱动的代理自我演化（ACE vs. MCE）

本项目是生成式人工智能课程大作业（方向一：**反馈驱动的代理自我演化 / Recursive Self-Improvement, RSI**）的完整复现与对照评测仓库。在**冻结开源大模型权重**（本地 `Qwen3-14B`，BF16 / greedy / non-thinking / 40K 上下文）的统一底盘下，实现了三种方法的受控对比与模块消融：

- **Baseline**：空上下文基线（FiNER 为零额外知识库的标准提示；AppWorld 为标准 ReAct 基线）。
- **ACE**（*Agentic Context Engineering*，arXiv:2510.04618v3）：通过“解题（Solver）→ 反思（Reflector）→ 整理（Curator）”流水线从训练反馈中增量演化结构化规则手册 `playbook.md`。
- **MCE**（*Meta Context Engineering*，arXiv:2601.21557v2）：通过双层闭环（外层 `Meta-Agent` 演化上下文工程技能 `SKILL.md`，内层 `Base-Agent` 批量分析训练轨迹并编写上下文文件与可选检索脚本）自动构建上下文。

> **详细项目说明书**（包含逐目录详解、系统架构设计、两数据集 ACE 版本差异披露、完整复现步骤与机理分析）请参阅：**[PROJECT_MANUAL.md](PROJECT_MANUAL.md)**。  
> **Word 版实验汇总报告**位于：[results/appworld/RSI_Experiment_Report_Summary_20261128.docx](results/appworld/RSI_Experiment_Report_Summary_20261128.docx)。

---

## 核心实验结果速览

### 1. FiNER（单轮金融实体 US GAAP 分类，100 题测试集）

| 方法 / 消融变体 | 关键设置 | Val (20题) | Test (100题) | 相对基线 (pp) | 95% Bootstrap CI |
| --- | --- | ---: | ---: | ---: | :---: |
| `baseline` | 空上下文 | 55.0% | **34.0%** | — | — |
| **`ace`** | 完整 3 角色 + 增量 `add/update/remove` | 80.0% | **60.0%** | **+26.0 pp** | `[+16, +37]` |
| **`mce`** | 双层元演化（产出静态 `rules.md`） | 90.0% | **58.0%** | **+24.0 pp** | `[+14, +34]` |
| `ace_no_reflection` | 消融：去除 Reflector（出现 2/100 输出循环） | 75.0% | 66.0% | +32.0 pp | `[+21, +43]` |
| `ace_rewrite` | 消融：每步全量重写 Playbook | 80.0% | 57.0% | +23.0 pp | `[+13, +33]` |
| `mce_fixed_skill` | 消融：关闭第 2 轮技能演化（产物与 MCE 完全同构） | 90.0% | 58.0% | +24.0 pp | `[+14, +34]` |

### 2. AppWorld（多步 Python REPL + 应用 API 交互，双卡 150 题正式测试集）

训练集 4 场景（12 题），验证选优集 10 场景（30 题，与旧版封顶场景隔离），测试集为官方 `test_normal`（25 场景 / 75 题）+ `test_challenge`（25 场景 / 75 题）共 **150 题/方法（450 次测试）**：

| 方法 | Dev TGC (30题) | Normal TGC (75题) | Normal SGC (25场景) | Challenge TGC (75题) | Challenge SGC (25场景) | **合并 TGC (150题)** | **合并 SGC (50场景)** | 40 步超时题数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 33.30% | 28.00% | 12.00% | 10.70% | 4.00% | **19.33%** (29/150) | **8.00%** (4/50) | 42 |
| **`ace`** | **50.00%** | 28.00% | **20.00%** | **14.70%** | **8.00%** | **21.33%** (32/150) | **14.00%** (7/50) | **31** |
| **`mce`** | **50.00%** | **30.70%** | 12.00% | 8.00% | 0.00% | **19.33%** (29/150) | **6.00%** (3/50) | 47 |

- **ACE vs. Baseline**：合并 TGC `+2.00 pp`，合并 SGC `+6.00 pp`（4/50 → 7/50），困难集 TGC `+4.00 pp`（10.7% → 14.7%），40 步超时死循环从 42 题降至 31 题。
- **MCE vs. Baseline**：常规集 TGC `+2.67 pp`（28.0% → 30.7%），但困难集负迁移 `-2.67 pp`（10.7% → 8.0%，SGC 0%），合并 TGC 持平。
- **ACE vs. MCE**：在合并 50 个场景上，**ACE 的整场景通过率（SGC）显著高于 MCE `+8.00 pp`**（20,000 次场景级 Bootstrap 95% CI 为 **`[+2.00, +16.00]`**，不跨 0）。

### 3. 重要透明披露：两个数据集上的 ACE 实现差异

为了同时覆盖论文通用框架与官方基准仓库的原始设定，本项目在两个数据集上使用的 ACE 更新规则存在明确区分（详见 [PROJECT_MANUAL.md](PROJECT_MANUAL.md#五重要说明两个数据集上使用的不同-ace-版本)）：

- **FiNER 数据集**：使用通用框架 [src/rsi/ace.py](src/rsi/ace.py)（`ACELearner`），Curator 支持 **`add / update / remove`** 三种增量操作，并维护 `helpful / harmful / neutral` 计数器（与 FiNER 消融组共享完全一致的代码哈希）。
- **AppWorld 数据集**：使用严格对齐官方 `ace-appworld` 仓库的 [src/rsi/ace_appworld.py](src/rsi/ace_appworld.py)（`AppWorldAddOnlyLearner`），使用原仓逐字固定的 Reflector/Curator 提示词，且 Curator **严格仅允许 `ADD`（只追加，不修改/不删除）**。

---

## 仓库目录结构

```text
.
├── README.md                          # 项目快速入口与核心结果总览
├── PROJECT_MANUAL.md                  # 完整项目说明书（架构、目录、ACE版本差异、复现指南、结果分析）
├── pyproject.toml                     # Python 包配置与依赖声明
├── src/rsi/                           # 核心算法与实验引擎源码（ACE / ACE-AppWorld / MCE / 本地推理 / 协议门控）
├── experiments/appworld_formal_retrain/ # AppWorld 双卡重训与 150 题正式评测调度脚本与锁定协议
├── scripts/                           # 数据准备、本地服务、审计校验与统计绘图脚本
├── configs/                           # 实验协议与环境依赖锁文件
├── tests/                             # 单元测试套件（确定性伪模型机制验证，0 外部调用）
├── docs/                              # 方法文档、协议审查与文献引用（references.bib）
└── results/                           # 正式实验汇总、配对 CSV、图表、Word 报告与冻结知识产物（不含大日志/权重）
```

---

## 快速运行单元测试（无需 GPU / 无需模型权重）

```bash
python3 -m pip install -e ".[dev]"
pytest tests/test_ace.py tests/test_ace_appworld.py tests/test_mce.py tests/test_protocol.py
```

（说明：部分涉及上游源码比对的测试如 `tests/test_appworld_conversation.py` 需先按说明书检出 `vendor/ace-appworld/` 后运行。）

如需复现本地模型推理或完整双卡实验，请按 **[PROJECT_MANUAL.md](PROJECT_MANUAL.md#七环境配置与复现指南)** 配置本地 `Qwen3-14B` 权重与 AppWorld 环境。
