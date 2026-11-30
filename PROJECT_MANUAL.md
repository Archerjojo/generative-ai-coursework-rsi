# 生成式人工智能大作业项目说明书

> **课题方向**：方向一 —— 基于反馈驱动的代理自我演化（Recursive Self-Improvement, RSI）  
> **核心复现论文**：ReAct (arXiv:2210.03629)、ACE (arXiv:2510.04618v3)、MCE (arXiv:2601.21557v2)  
> **统一实验底盘**：本地冻结开源模型 `Qwen3-14B`（BF16 / SDPA / `temperature=0.0` 贪婪解码 / 关闭思考模式 / 40K 上下文窗口 / 12,000 字节知识库上限）

本说明书面向**首次阅读、复现或评估本仓库的读者与评审者**，系统介绍：
1. 仓库完整目录结构与每个目录的作用；
2. 项目的整体架构、防泄漏协议与三类方法的具体设计；
3. **两个数据集（FiNER 与 AppWorld）上采用不同 ACE 版本的详细说明与原因**；
4. 全部正式实验与消融实验的完整数据、统计区间与机理分析；
5. 环境部署、单元测试与复现操作指南。

---

## 一、项目背景与研究目标

传统大模型应用依赖人工反复编写系统提示词（Prompt Engineering）。近期代表性工作提出在**不微调模型参数（Frozen Weights）**的前提下，让代理基于环境或标注反馈自主迭代优化外部上下文：

1. **ReAct**（Yao et al., 2022）：将“推理（Reasoning）”与“行动（Acting）”交替编排，作为多步交互任务的统一执行基线。
2. **ACE（Agentic Context Engineering）**（Zhang et al., 2025, `2510.04618v3`）：把上下文建模为结构化、可增量演化的经验手册（Playbook），通过 **Generator（解题）→ Reflector（反思）→ Curator（整理）** 三个角色持续吸收错题教训，避免全量重写导致的信息坍缩（Context Collapse）。
3. **MCE（Meta Context Engineering）**（Ye et al., 2026, `2601.21557v2`）：引入双层进化闭环——外层 **Meta-Agent** 迭代优化上下文工程方法论（`SKILL.md`），内层 **Base-Agent** 根据 `SKILL.md` 批量检视全部训练轨迹，在沙盒内自由编写多文件知识库与可选 Python 检索函数（`retrieve_context.py`）。

**本项目目标**：在完全可控、零数据泄漏的本地开源 14B 模型底盘上，跨越**单轮领域分类（FiNER）**与**多步代码/API 交互（AppWorld）**两类截然不同的任务，系统检验 Baseline、ACE、MCE 及其核心模块消融的真实收益、稳定性与泛化边界。

---

## 二、仓库目录结构与各目录说明

为了保持仓库整洁并符合 GitHub 单文件大小限制，仓库**仅包含源码、脚本、协议、测试、文档以及核心正式结果与冻结产物**；本地大模型权重、数据集原始文件、虚拟环境（`.venv*`）、SQLite 请求缓存与数百 MB 的原始推理日志（`generations.jsonl`）均通过 `.gitignore` 排除。

```text
.
├── README.md                                 # 仓库首页摘要与核心指标速览
├── PROJECT_MANUAL.md                         # 本说明书（面向使用者的全量说明文档）
├── pyproject.toml                            # Python 打包配置、依赖与 pytest 设置
├── .gitignore                                # 忽略虚拟环境、权重、原始数据与超大日志
│
├── src/rsi/                                  # 【核心代码库】算法实现、评测适配、本地推理与防泄漏协议
│   ├── ace.py                                # 通用 ACE 框架（支持 add/update/remove、消融开关与容量控制）
│   ├── ace_appworld.py                       # AppWorld 官方对齐版 ACE（原生提示词 + 严格 ADD-only）
│   ├── appworld_conversation.py              # AppWorld 有序对话轨迹序列化（对齐上游格式）
│   ├── mce.py                                # MCE 双层元演化框架（Meta-Agent + Base-Agent + 受限检索沙盒）
│   ├── finer.py                              # FiNER 数据集加载、渲染、解析与精确匹配评测
│   ├── appworld_env.py                       # AppWorld Python REPL 适配器与官方 TGC/SGC 聚合器
│   ├── runner.py                             # 共享实验运行器（训练、验证、测试闸门、哈希锁）
│   ├── local_runner.py                       # 本地 Qwen3 实验运行器（含 MCE 紧凑轨迹视图与角色约束）
│   ├── local_server.py                       # 本地 OpenAI 兼容推理服务（强制禁用 thinking token 与精确计费）
│   ├── local_client.py                       # 本地客户端（推理前校验精确 token 上限 + SQLite 确定性缓存）
│   ├── client.py                             # 通用客户端与预算/请求账本抽象
│   ├── protocol.py                           # 实验身份锁定（experiment.json）与全局冻结闸门（frozen.json）
│   ├── training_evidence.py                  # 训练证据分页只读存储（防止测试集泄漏至学习角色）
│   ├── training_view.py / local_training_view.py # 训练轨迹视图构造与预算裁剪
│   ├── cli.py / io.py / clock.py             # 命令行入口、原子 JSON 写入与单调时钟工具
│   └── prompts/appworld_ace/                 # 从官方 ace-appworld 仓库逐字固定的 Reflector/Curator 提示词及 SHA256 清单
│
├── experiments/appworld_formal_retrain/      # 【AppWorld 双卡正式实验调度套件】
│   ├── build_plan.py                         # 读取官方切分 ID 并生成锁定计划 plan.json 与三组协议
│   ├── plan.json                             # 锁定的 train(12) / val(30) / test_normal(75) / test_challenge(75) 切分与双卡分片
│   ├── protocols/                            # baseline.json、ace.json、mce.json 三组正式协议
│   ├── launch_services.py                    # 双卡（GPU0 / GPU1）本地模型服务安全拉起与健康校验
│   ├── stop_services.py                      # 基于 UID/PID/start_ticks/argv 精确校验的安全停服脚本
│   ├── run_experiment.py                     # 两阶段编排器（阶段一训练选优冻结 + 阶段二双卡并行测试 + 40K 溢出安全截断）
│   ├── watch_progress.py                     # 终端实时进度看板（Ctrl+C 仅退出看板，不影响后台运行）
│   └── summarize_results.py                  # 生成 FINAL_SUMMARY.md、paired_test_tasks.csv 与 20,000 次场景级 Bootstrap 检验
│
├── scripts/                                  # 【工程辅助、数据准备与审计脚本】
│   ├── prepare_finer.py                      # FiNER 数据集构建与清单生成
│   ├── setup_appworld.sh                     # AppWorld 独立 Python 3.11 环境与数据安装脚本
│   ├── local_study.py / run_local_study.py   # 本地正式研究（FiNER + 历史 AppWorld）主流程脚本
│   ├── analyze_local_results.py / analyze_results.py # 配对统计检验与图表绘制
│   └── audit_*.py / check_*.py / validate_*.py # 容量预检、执行审计、协议校验与恢复脚本
│
├── configs/                                  # 【协议配置与依赖锁】
│   ├── formal_finer.json / formal_appworld.json # 正式实验基准配置
│   ├── ace_appworld_add_only.json            # AppWorld ADD-only 协议模板
│   ├── requirements-research.lock            # 主研究环境依赖锁
│   └── requirements-appworld.lock            # AppWorld 环境依赖锁
│
├── tests/                                    # 【自动化单元测试（20+ 测试文件）】
│   ├── test_ace.py / test_ace_appworld.py    # 通用 ACE、ADD-only、回滚、预算与消融机制测试
│   ├── test_mce.py                           # MCE 双层迭代、固定技能消融、检索沙盒隔离测试
│   ├── test_protocol.py / test_runner.py     # 冻结闸门、测试集隔离、哈希锁定测试
│   └── test_local_*.py / test_training_*.py  # 本地服务端、客户端溢出保护与训练证据访问权限测试
│
├── docs/                                     # 【技术设计文档与参考文献】
│   ├── ARCHITECTURE.md                       # 总体系统架构设计说明
│   ├── ACE.md / ACE_APPWORLD_ADD_ONLY.md     # ACE 通用版与 AppWorld ADD-only 适配文档
│   ├── MCE.md                                # MCE 双层闭环与沙盒机制文档
│   ├── DATA.md / APPWORLD.md                 # FiNER 与 AppWorld 数据来源、切分与评测规范
│   ├── FORMAL_PROTOCOL_REVIEW.md             # 正式实验协议与统计学口径审查
│   ├── CONTEXT_40K_CONTINUATION.md           # 32K → 40K 上下文扩展准入与验证说明
│   └── references.bib                        # ReAct、ACE、MCE、FiNER、AppWorld 等 BibTeX 引用
│
└── results/                                  # 【已归档的正式实验成果与冻结知识库】
    ├── finer/                                # FiNER 100 题正式结果、消融统计、配对 CSV、PNG/SVG 图表与冻结知识产物
    │   ├── analysis.md                       # FiNER 正式成绩与消融统计分析报告
    │   ├── scores.csv / paired_comparisons.csv / statistics.json
    │   ├── figures/                          # finer_scores & finer_paired_differences 高清图
    │   └── artifacts/                        # ace / ace_no_reflection / ace_rewrite / mce / mce_fixed_skill 冻结知识库
    └── appworld/                             # AppWorld 双卡 150 题正式结果、配对表、Word 报告与冻结知识产物
        ├── STAGE1_REPORT.md / stage1_summary.json # 阶段一（12 题训练 + 30 题 Dev 选优）冻结报告
        ├── FINAL_SUMMARY.md / final_summary.json  # 阶段二（75 Normal + 75 Challenge = 150 题）正式汇总
        ├── paired_test_tasks.csv             # 150 道测试题逐题得分与执行步数配对表
        ├── all_frozen.json / offline_checks.json  # 全局冻结闸门摘要与离线检查记录
        ├── RSI_Experiment_Report_Summary_20261128.docx # 完整排版 Word 实验汇报文档
        └── artifacts/                        # AppWorld 冻结的 ace/playbook.md 与 mce/rules.md & SKILL.md
```

---

## 三、项目整体设计与核心机制

### 1. 严格控制变量的统一底盘

为了保证 Baseline、ACE、MCE 之间的对比只反映**上下文演化机制本身的差异**，所有方法严格共享以下约束：

| 控制维度 | 统一配置 | 说明 |
| --- | --- | --- |
| 基础模型 | `Qwen3-14B`（本地权重，完全冻结） | 权重版本 `40c069824f4251a91eefaf281ebe4c544efd3e18`，BF16 + SDPA |
| 解码策略 | `temperature=0.0`, `top_p=1.0`, `seed=42` | 确定性贪婪解码，消除采样方差干扰 |
| 思考模式 | `enable_thinking=False` + `suppress_think_tokens_v1` | 服务端直接屏蔽 `<think>` / `</think>` token ID（151667, 151668） |
| 上下文窗口 | 输入+输出总计 `40,960` tokens，单次最大输出 `4,096` tokens | 每次请求前由客户端通过精确分词器校验长度 |
| 外部知识容量 | 严格上限 **`12,000` UTF-8 字节** | 无论 ACE 规则手册还是 MCE 文件集合，注入解题器的渲染上下文均不得超限 |
| 公共解题器 | 同一套任务 Prompt 与解析器 | 外部上下文统一通过 `render(query) -> str` 注入，避免不同方法靠“换更好的解题 Prompt”作弊 |

### 2. 防数据泄漏与两阶段冻结闸门

本项目在代码层（[src/rsi/protocol.py](src/rsi/protocol.py)、[src/rsi/runner.py](src/rsi/runner.py)）硬编码了三道隔离防线：

1. **切分隔离**：只有 `split == "train"` 的轨迹允许调用 `score(include_feedback=True)` 和 `training_reference()`；验证集（`val`）仅向优化器暴露**单一标量总分**，绝不暴露逐题答案或错误细节；测试集（`test` / `test_normal` / `test_challenge`）在学习阶段完全不可访问。
2. **阶段一选优与全局冻结（`all_frozen.json`）**：所有方法先在同一验证集上采用 **`strict-best`** 策略（严格高于历史最优才更新，平分保留更早版本）选定唯一最佳知识库，连同代码哈希、切分 ID 和产物 SHA-256 一并写入 `frozen.json` 与 `all_frozen.json`。
3. **阶段二单次冻结测试**：只有在所有方法全部冻结且闸门校验通过后，测试集才允许解锁运行，且不再据此调整任何超参数或规则。

### 3. 三种方法的工程实现机制

- **Baseline**：`render(query) -> ""`，直接评测空知识库表现。
- **ACE**：
  - 按 epoch 顺序遍历训练集，逐题执行 `Solver` 收集训练轨迹与反馈；
  - `Reflector` 根据题目、轨迹、标准答案/评测报告诊断根因与关键经验；
  - `Curator` 输出结构化 JSON 操作，更新 `Playbook`；每次修改若违反格式或超过 12,000 字节上限则整事务回滚；
  - 每个 epoch 结束后在验证集上评分，最终保留验证集最优的 Playbook。
- **MCE**：
  - 每轮迭代中，外层 `Meta-Agent` 审视历史所有候选的 `SKILL.md`、知识库与训练/验证标量分，提出新版工程技能 `SKILL.md`；
  - 内层 `Base-Agent` 在受限文件工具沙盒内（最多 8 步，支持 `list / read / write / delete / finish`），一次性审阅训练集压缩反馈（AppWorld 采用 `mce-appworld-compact-v1` 协议将 12 题轨迹控制在 ~30.5K tokens 以适配 40K 窗口），编写上下文文件（如 `rules.md`）以及可选的纯函数检索脚本 `retrieve_context.py`（通过 AST 白名单与独立子进程沙盒运行，禁止网络与文件 I/O）；
  - 同样按验证集 `strict-best` 选优并冻结。

### 4. AppWorld 阶段二工程健壮性设计

在 [experiments/appworld_formal_retrain/run_experiment.py](experiments/appworld_formal_retrain/run_experiment.py) 中，针对长链路复杂任务加入了两项关键工程保障：
- **双卡场景级分片并行**：将 `test_normal`（25 场景）与 `test_challenge`（25 场景）按完整场景（每场景 3 题）确定性拆分为 `13 场景 (GPU 0)` + `12 场景 (GPU 1)` 并行评测，支持 `--resume` 按题断点续跑，最后由官方 `Metric.compute_metrics` 合并计算 TGC/SGC。
- **40K 溢出确定性截断保护**：原版 AppWorld 适配器在极端情况下（单步 `print` 输出数十万字符）会直接触发 40K 溢出中断。我们在阶段二请求外层加入了与上游 AppWorld 语义一致的**仅在超限时触发**的裁剪保护（保持系统提示、示例与冻结知识库 100% 完整，优先省略旧 `Output:` 为 `[NOT SHOWN FOR BREVITY]`，再按 20,000 字符/二分收缩截断当前超长 `Output:` 并标注 `[REST NOT SHOWN FOR BREVITY]`），并对每次触发写入审计日志（实际仅在 `test_challenge` 中触发：baseline 8 题 / ace 3 题 / mce 0 题）。

---

## 四、数据集切分与核心评测指标定义

### 1. 数据集规模总览

| 数据集 | 任务类型 | 训练集 (Train) | 验证集 (Val / Dev) | 测试集 (Test) | 对应官方全量测试集 |
| --- | --- | ---: | ---: | ---: | ---: |
| **FiNER** | 单轮金融实体 US GAAP 标签分类 | 40 题 | 20 题 | **100 题** | 固定采样正式集 |
| **AppWorld** | 多步 Python REPL + 9 款应用 API 交互 | 4 场景 (12 题) | 10 场景 (30 题) | **50 场景 = 150 题/方法**（25 Normal + 25 Challenge） | 195 场景 = 585 题（56 Normal + 139 Challenge） |

> 注：AppWorld 阶段一曾遇到旧版 2 场景（6 题）验证集空库得分 83.3% 导致选优天花板失效的问题；本轮正式重训明确排除了这 2 个旧场景，改用 10 个全新验证场景（30 题），彻底恢复了验证选优区分度。测试集 25+25 场景按 `seed=20261123` 抽取，是官方全量切分的精确前缀。

### 2. 核心指标含义

- **FiNER Score (%)**：预测标签与标准答案完全一致的样本比例（100 题精确匹配率）。
- **TGC（Task Goal Completion，%）**：AppWorld 主指标，单道任务通过全部官方自动化单元测试的比例（如 `32/150 = 21.33%`）。
- **SGC（Scenario Goal Completion，%）**：AppWorld 严苛指标，按**完整场景**计算。每个场景包含 3 道关联任务，**必须 3 题全对**才计为 1 个成功场景（如 `7/50 = 14.00%`），衡量复杂连续任务的稳定性。
- **百分点（pp）**：两个百分比的绝对差值（`Method % - Baseline %`）。
- **逐题配对（`+A / -B`，净变化）**：同一测试题集上，`+A` 表示相对参照组新做对的题数（改善），`-B` 表示原本做对但改后做错的题数（退步）。
- **Bootstrap 95% 置信区间**：FiNER 按样本重采样 10,000 次，AppWorld 按完整场景（而非单题，避免同场景相关性低估方差）重采样 20,000 次。区间**不跨 0**表示统计显著，**跨 0**表示尚不足以排除测试抽样随机波动。
- **40 步超时题数（Hit-40）**：AppWorld 单题最大交互上限为 40 步，打满 40 步说明代理陷入重复报错死循环，越低代表推理越高效。

---

## 五、重要说明：两个数据集上使用的不同 ACE 版本

**这是阅读与引用本仓库实验结果时最需要明确的一点**：本项目在 FiNER 与 AppWorld 上分别采用了两套语义略有差异的 ACE 实现，两者均保留在 `src/rsi/` 中，便于对照研究：

| 对比维度 | FiNER 数据集所用版本（通用增量版） | AppWorld 数据集所用版本（官方原生 `ADD-only` 版） |
| --- | --- | --- |
| **实现模块** | [src/rsi/ace.py](src/rsi/ace.py) (`ACELearner`) | [src/rsi/ace_appworld.py](src/rsi/ace_appworld.py) (`AppWorldAddOnlyLearner`) |
| **协议标识** | `local-formal-v4-capacity-rejection` | `appworld-upstream-conversation-add-only-v2` |
| **Reflector / Curator 提示词** | 项目统一编写的结构化 JSON 通用提示词 | 从官方 `ace-appworld` 仓库逐字提取并校验 SHA-256 的原版提示词（`src/rsi/prompts/appworld_ace/`） |
| **允许的 Curator 操作** | **`add` / `update` / `remove`**（增量增删改） | **严格仅允许 `ADD`**（只追加新条目，禁止修改或删除已有条目） |
| **条目计数器与去重** | 维护 `helpful / harmful / neutral` 计数，并做规范化文本精确去重 | 保留原生计数器字段（不强制修改旧条），跳过自动去重以严格对齐上游行为 |
| **容量超限策略** | `reject_update`（超 12 KB 仅拒绝当前更新，继续后续样本） | `strict`（严格受限于 12 KB 上限，本轮最终生成 18 条 / 5,605 B，未触顶） |
| **实际操作统计** | FiNER 选中 Epoch 1 共执行 `add: 8, update: 38, remove: 1`，最终保留 7 条高度凝练的长规则（~10.3 KB） | AppWorld 选中 Epoch 1 共追加 18 条原子规则（5,605 B），0 次删除/修改 |
| **配套消融关系** | FiNER 的 `ace_no_reflection`、`ace_rewrite` 消融**完全基于本版本**（三者 `src/rsi/ace.py` SHA-256 完全一致），在 FiNER 内部保持严格单一变量控制 | AppWorld 150 题正式测试聚焦 `baseline` / `ace` / `mce` 三主力臂，未重复跑去反思/重写消融 |

**为什么存在这一差异？**  
1. ACE 论文在通用方法描述中讨论了结构化增量更新与维护，而其公开发布的 AppWorld 参考实现（`ace-appworld`）采用的是特定于 ReAct 对话历史的纯追加（`ADD-only`）Curator。
2. 项目先期在 FiNER 上完成了通用增量版与全套消融（且 60% vs. 基线 34% 已验证清晰）；后期针对 AppWorld 排查训练链条后，为了与官方基准实现保持最高保真度，在独立模块 `ace_appworld.py` 中重构了原生有序对话反馈与 `ADD-only` 版本并完成了 150 题双卡正式重训。
3. 在论文或报告撰写中，建议如实说明“**FiNER 采用通用 `add/update/remove` 增量演化并完成模块消融；AppWorld 严格对齐官方 `ace-appworld` 原生提示词与 `ADD-only` 机制**”，切勿将二者混为一谈。

---

## 六、完整实验结果与客观机理分析

### 1. FiNER 正式实验与消融实验结果（100 题测试集）

数据来源：[results/finer/analysis.md](results/finer/analysis.md)、[results/finer/scores.csv](results/finer/scores.csv)、[results/finer/paired_comparisons.csv](results/finer/paired_comparisons.csv)

| 方法 / 消融变体 | 消融/机制说明 | Val (20题) | Test (100题) | 相对基线 | 相对完整版差异 (95% CI) |
| --- | --- | ---: | ---: | ---: | :---: |
| `baseline` | 空上下文 | 55.0% | **34.0%** | — | — |
| **`ace`（完整）** | 3 角色 + 增量 `add/update/remove` | 80.0% | **60.0%** | **+26.0 pp** | 参照组（0 格式异常） |
| `ace_no_reflection` | 去除 Reflector，Curator 直读轨迹 | 75.0% | 66.0% | +32.0 pp | `+6.0 pp [-2, +14]`（跨 0；且出现 **2/100 输出死循环**） |
| `ace_rewrite` | 每步全量重写整本 Playbook | 80.0% | 57.0% | +23.0 pp | `-3.0 pp [-12, +5]`（跨 0） |
| **`mce`（完整）** | 双层元演化（产出静态 `rules.md`） | 90.0% | **58.0%** | **+24.0 pp** | 参照组 |
| `mce_fixed_skill` | 关闭第 2 轮 `SKILL.md` 演化 | 90.0% | 58.0% | +24.0 pp | `0.0 pp [0, 0]`（100 题逐题完全一致，冻结产物同构） |

**FiNER 关键发现**：
- **主效果显著**：ACE（+26 pp，95% CI `[+16, +37]`）与 MCE（+24 pp，95% CI `[+14, +34]`）均以高度统计显著的优势超越基线，证明在领域知识密集型单轮任务上，冻结模型结合外部上下文演化非常有效。
- **消融洞见**：
  - 去掉反思器（`ace_no_reflection`）虽然在 100 题上未见统计显著退步，但引入了 `2/100` 的模型输出循环异常，说明 Reflector 对抑制规则噪音、保障输出可靠性有重要作用；
  - 全量重写（`ace_rewrite`）略低于增量更新（57% vs. 60%），符合 ACE 论文关于增量演化减少信息丢失的直觉；
  - 固定技能消融（`mce_fixed_skill`）与完整 MCE 产出完全相同的冻结知识库，表明在 14B 模型 + 2 轮短迭代条件下尚未观察到有效的二阶元技能进化。

### 2. AppWorld 双卡正式重训与 150 题评测结果

数据来源：[results/appworld/STAGE1_REPORT.md](results/appworld/STAGE1_REPORT.md)、[results/appworld/FINAL_SUMMARY.md](results/appworld/FINAL_SUMMARY.md)、[results/appworld/paired_test_tasks.csv](results/appworld/paired_test_tasks.csv)

#### （1）阶段一：12 题训练 + 30 题验证集（Dev）选优

| 方法 | Dev TGC (30题) | Dev SGC (10场景) | 相对基线逐题配对 | 选中轮次与冻结产物 | 阶段一请求数 / 总 Tokens |
| --- | ---: | ---: | :---: | --- | ---: |
| `baseline` | 33.30% (10/30) | 10.00% (1/10) | — | 空库 | 525 / 4.15M |
| **`ace`** | **50.00% (15/30)** | **40.00% (4/10)** | **+5 / -0（零退化）** | Epoch 1（18 条规则，5,605 B） | 1,330 / 11.30M |
| **`mce`** | **50.00% (15/30)** | **30.00% (3/10)** | **+5 / -0（零退化）** | Iter 1（`rules.md`，4,056 B；Iter 2 跌至 43.3% 被 `strict-best` 淘汰） | 2,237 / 19.05M |

#### （2）阶段二：150 题冻结测试集（75 Normal + 75 Challenge）

| 方法 | Normal TGC (75题) | Normal SGC (25场景) | Challenge TGC (75题) | Challenge SGC (25场景) | **合并 TGC (150题)** | **合并 SGC (50场景)** | 40 步超时题数 (Normal/Challenge) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `baseline` | 28.00% (21/75) | 12.00% (3/25) | 10.70% (8/75) | 4.00% (1/25) | **19.33% (29/150)** | **8.00% (4/50)** | 42 (20 / 22) |
| **`ace`** | 28.00% (21/75) | **20.00% (5/25)** | **14.70% (11/75)** | **8.00% (2/25)** | **21.33% (32/150)** | **14.00% (7/50)** | **31 (12 / 19)** |
| **`mce`** | **30.70% (23/75)** | 12.00% (3/25) | 8.00% (6/75) | 0.00% (0/25) | **19.33% (29/150)** | **6.00% (3/50)** | 47 (20 / 27) |

#### （3）场景级配对 Bootstrap 95% 置信区间（20,000 次重采样）

| 切分 | 比较 | TGC 差值 (pp) | TGC 95% CI | SGC 差值 (pp) | SGC 95% CI | 逐题改善 / 退步 |
| --- | --- | ---: | :---: | ---: | :---: | :---: |
| `test_normal` | `ace - baseline` | +0.00 | `[-9.33, +9.33]` | +8.00 | `[-8.00, +24.00]` | `+5 / -5 (0)` |
| `test_normal` | `mce - baseline` | +2.67 | `[-10.67, +14.67]` | +0.00 | `[-12.00, +12.00]` | `+11 / -9 (+2)` |
| `test_challenge` | `ace - baseline` | +4.00 | `[-2.67, +13.33]` | +4.00 | `[0.00, +12.00]` | `+6 / -3 (+3)` |
| `test_challenge` | `mce - baseline` | -2.67 | `[-8.00, +2.67]` | -4.00 | `[-12.00, 0.00]` | `+2 / -4 (-2)` |
| `combined_150` | `ace - baseline` | +2.00 | `[-4.00, +8.67]` | +6.00 | `[-2.00, +14.00]` | `+11 / -8 (+3)` |
| `combined_150` | `mce - baseline` | 0.00 | `[-6.67, +6.67]` | -2.00 | `[-10.00, +4.00]` | `+13 / -13 (0)` |
| `combined_150` | **`ace - mce`** | +2.00 | `[-6.00, +10.67]` | **+8.00*** | **`[+2.00, +16.00]`** | `+14 / -11 (+3)` |

> 本轮 AppWorld 正式实验总计完成 **15,587 次**真实本地生成，消耗 **148,529,193** tokens，失败请求为 0、缺失统计为 0。

### 3. 跨数据集机理总结（为何 FiNER 双赢，AppWorld 出现分化？）

1. **知识形态决定了跨场景泛化能力**：
   - 查看冻结产物 [results/appworld/artifacts/ace/playbook.md](results/appworld/artifacts/ace/playbook.md) 可知，ACE 提炼的是 18 条**高度通用的行为策略与检查清单**（如使用 `while True` 完整分页、无返回值需求时不向 `complete_task` 传参、先检查 API 返回结构再解析）。这些策略可以跨 App 迁移，因此在跨应用的 `test_challenge` 上仍录得 `+4.00 pp` TGC 增益，合并 SGC 几乎翻倍（8% → 14%），且显著压低了 40 步死循环（42 → 31 题）。
   - 查看冻结产物 [results/appworld/artifacts/mce/rules.md](results/appworld/artifacts/mce/rules.md) 可知，MCE 在 4 个训练场景（主要涉及 Venmo、Phone、File System）上生成了**按具体 App 编写的静态 API 调用规范**，且 14B 模型未能自主写出动态按需检索脚本 `retrieve_context.py`。因此在分布相近的 `test_normal` 上能带来 `+2.67 pp` 收益，但面对跨 App、高复杂度的 `test_challenge` 时，不相关的静态 API 模板反而干扰了模型注意力，导致负迁移（`-2.67 pp`）与 40 步超时激增（27/75 题）。
2. **小模型上的元演化瓶颈与成本差异**：
   - 在 14B 参数量级下，MCE 第 2 轮生成的 `SKILL.md` 与第 1 轮完全相同（`identical=True`），且第 2 轮重写的 `rules.md` 反而导致验证集掉分（50.0% → 43.3%），验证了 `strict-best` 选优与早停的必要性；同时 MCE 阶段一训练成本（19.05M tokens）约为 ACE（11.30M tokens）的 1.7 倍。

---

## 七、环境配置与复现指南

### 1. 离线快速验证（任意带 Python ≥ 3.11 的机器，无需 GPU）

```bash
git clone https://github.com/Archerjojo/generative-ai-coursework-rsi.git
cd generative-ai-coursework-rsi
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/test_ace.py tests/test_ace_appworld.py tests/test_mce.py tests/test_protocol.py
```

所有上述核心机制单元测试均使用确定性伪模型与本地合成环境，0 网络请求、0 费用，用于验证 ACE（含 `ADD-only`）、MCE、检索沙盒与防泄漏闸门逻辑（注：`tests/test_appworld_conversation.py` 中的上游代码一致性测试需先按第 2 节检出 `vendor/ace-appworld/` 后运行）。

### 2. 完整本地复现前置条件（需 GPU 服务器）

由于大模型权重与外部评测基准体积较大，未直接打包进 Git 仓库，复现完整实验前需自行准备：
1. **本地模型权重**：下载 `Qwen/Qwen3-14B` 至本地目录（如 `/path/to/models/Qwen3-14B`），推荐使用至少 1–2 张 80GB 显存 GPU（如 A100 / A800）以支持 BF16 + 40K 上下文推理。
2. **FiNER 数据集**：运行 `python scripts/prepare_finer.py` 生成本地 `data/finer/` 切分与清单。
3. **AppWorld 基准与上游提示词**：
   - 参考 `scripts/setup_appworld.sh` 安装 Python 3.11 独立环境与 AppWorld 官方数据包（`appworld install` & `appworld download data`），放入 `.appworld/`；
   - 检出官方 `ace-appworld` 仓库的 `experiments/prompts/react.txt` 至 `vendor/ace-appworld/experiments/prompts/`（供 `AppWorldEnv` 加载统一的 ReAct 基线模板）。

### 3. 运行 AppWorld 双卡正式实验示例

参考 `experiments/appworld_formal_retrain/` 中的脚本（运行前请按本机环境更新 `build_plan.py` / `plan.json` 中的本地模型路径、Python 解释器路径与 GPU UUID）：

```bash
# 1. 离线检查计划、协议与 40K 预算（0 次模型调用）
python experiments/appworld_formal_retrain/run_experiment.py --offline

# 2. 阶段一：训练 ACE & MCE + 30 题验证集选优 + 全局冻结
python experiments/appworld_formal_retrain/run_experiment.py --stage stage1

# 3. 阶段二：双卡并行执行 150 题冻结测试并自动汇总统计（支持 --resume 断点续跑）
python experiments/appworld_formal_retrain/run_experiment.py --stage stage2 --resume

# 4. 实时查看运行进度（另开终端）
python experiments/appworld_formal_retrain/watch_progress.py
```

---

## 八、局限性声明

1. **单模型与单随机种子**：全部正式实验在本地冻结 `Qwen3-14B`（`seed=42`）上完成，不声称复现原论文使用闭源或 671B 超大模型时的绝对分数，也不包含更换训练随机种子的方差估计。
2. **AppWorld 样本范围**：AppWorld 正式测试为官方 `test_normal`（25/56 场景）与 `test_challenge`（25/139 场景）的预声明子集（共 150 题/方法），属于透明标注的**采样评测（Sampled Evaluation）**而非官方 585 题全量分数；训练集为 4 场景（12 题），窄分布限制了方法对未见 App 的覆盖广度。
3. **双数据集 ACE 协议口径**：如第五节所述，FiNER 使用 `add/update/remove` 通用增量版，AppWorld 使用原生 `ADD-only` 版，跨数据集比较时应结合任务结构与操作集差异综合解读。

---

## 九、参考文献

详见 [docs/references.bib](docs/references.bib)：
- Yao et al. (2022). *ReAct: Synergizing Reasoning and Acting in Language Models*. arXiv:2210.03629.
- Zhang et al. (2025). *Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models*. arXiv:2510.04618v3.
- Ye et al. (2026). *Meta Context Engineering via Agentic Skill Evolution*. arXiv:2601.21557v2.
- Loukas et al. (2022). *FiNER: Financial Numeric Entity Recognition for XBRL Tagging*. ACL 2022.
- Trivedi et al. (2024). *AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents*. ACL 2024.
