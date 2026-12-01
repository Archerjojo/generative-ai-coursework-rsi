# RV-ACE：回放验证的增量上下文演化（方案与运行指南）

> 状态：阶段 0、1 已完成；阶段 2 五臂训练中，`rv_no_filter` 有 3 项训练题失败，按修订 1 修复（见 `AMENDMENT-1.md`）。预登记的参数一个都没有改动。
> 本文件是预先登记的方案：假设、参数、分析方式都在运行前写定。运行中如需改动任何参数，先停下来沟通，不要自行调整。

## 1. 一句话

ACE 的 Curator 每写出一次规则更新，**先在训练集上用确定性回放检验**：这次更新必须让产生它的那道训练题变好，并且不能把之前做对的训练题做错；通过才写进 playbook，否则整笔更新回滚（FiNER 上允许带着失败信息重试一次）。

这对应任务书选题一“任务执行—反馈分析—策略改进—**效果验证**”闭环中的最后一步。原版 ACE 只在每轮结束时用验证集的单个标量分数选版本，从不检验单条更新。

## 2. 动机（证据都来自本仓库 `results/`）

| 观察 | 说明的问题 |
| --- | --- |
| AppWorld ACE 的 18 条规则计数全是 `helpful=0, harmful=0`（ADD-only 按上游设计不更新计数） | 没有任何规则经过效果检验，写进去就留下 |
| FiNER ACE playbook 中有规则直接写入训练实例：b000001 提到 `'150.0'`，b000004 提到 `'2.5'`，b000003 提到 `'4.5%'` | Curator 看得到标准答案，会把实例写成规则，属于记忆 |
| 整本重写消融：playbook 从 10,882 B 缩到 1,251 B，准确率只降 3 个百分点 | playbook 大部分内容对结果没有作用 |
| 去反思消融分数不降反升 | 多一个 LLM 环节不能保证规则质量，应该看结果 |
| FiNER 上 MCE 验证 90%、测试 58%；20 题验证集标准误约 11 个百分点 | 只靠小验证集的标量选版本，信号太弱 |

现有协议是贪婪解码（`temperature=0`、`seed=42`）加响应缓存。同一道题在 P 和 P′ 下各跑一次，**唯一差别就是这次更新**，结果变化可以直接归因，没有采样噪声。这个条件现有实验已经具备，ACE 没有利用。

## 3. 方法定义

### 3.1 一次事务的处理流程

对训练题 x、当前 playbook P：

1. **执行、反思、生成更新**：与原版 ACE 完全相同（FiNER 用 `src/rsi/ace.py` 的提示词和 add/update/remove；AppWorld 用逐字提取的上游提示词和 ADD-only），得到候选 P′。
2. **分流**：
   - Curator 因超容量被拒（`rejected_capacity`）：原样保留 ACE 的处理，不进入门控。
   - P′ 与 P 的规则内容（id、section、content）完全相同，只有计数器变化：直接提交，与 ACE 一致，不进入门控。
   - 其余情况（有新增、修改或删除）进入门控。
3. **防记忆过滤**（确定性，不调用模型）：只检查新增或修改过的规则。
   - 词序列：规则正文与源题 query 之间有连续 8 个相同的词（NFKC、忽略大小写，按字母数字串切词）即拒绝。
   - 实例数值（只在 FiNER 上启用）：规则中出现源题 query 里的数值即拒绝。只算带小数点或至少 3 位数字的数值，去掉千分位逗号，所以 `10-K` 里的 10、步骤编号 1 不会触发，`150.0`、`2.5`、`2019` 会触发。
4. **源题回放**：s = score(x; P)，s′ = score(x; P′)。若 s < 1，要求 s′ > s；若 s = 1，要求 s′ = 1。
5. **回归检查**：从“最近一次观测为做对（得分 1）”的其他训练题里，按固定种子抽 k 道，记为 R。
   - FiNER（`exact`）：R 中每道题分别在 P 和 P′ 下回放，要求 P′ 下得分不低于 P 下得分。
   - AppWorld（`after_only`）：只在 P′ 下回放，要求不低于最近一次观测值。这是近似，会偏向误拒，换来每次更新只多 k 条整轨迹。
   - “最近一次观测”从磁盘上的逐题记录重建，断点续跑与一次跑完的判定完全相同。
6. **重试**（只在 FiNER 上，最多 1 次）：把验证结果交给 Curator，包括拒绝原因（防记忆 / 源题未改善 / 回归）、源题前后得分、P′ 下源题的预测、被破坏的回归题数量，以及违规规则 id。全部是训练集信息。Curator 从原 P 重新给出操作，再走第 3～5 步。重试输出无效或超容量，按拒绝处理。
7. **验证不可得时不提交**：下列两种情况都记作 `rejected_unverified`，P 保持不变，同样整笔回滚。
   - 回放拿不到可用结果：求解器一直循环到输出上限（`finish_reason="length"`），或答案解析器拒绝该响应。这类回放在 `learning/rv_replay/` 里标为不可用并缓存，续跑时不再重复调用。
   - Curator 的两次有界尝试都给出无效提案（`Invalid bullet content`、输出无法解析等）。这一类发生在还没有任何候选可检验的时候，因此不重试。

   上游 ACE 把这两种情况都记为该题失败（`status=failed`），并且续跑时不会重试失败记录，因此一个坏样本就会让整个臂无法冻结。RV-ACE 的规则是“只有被验证过的更新才会被提交”，不可验证的更新同样不提交，于是提级为“这一题没有更新”，而不是“这一次运行失败”。
8. **提交或回滚**：通过则 P ← P′；否则 P 不变，计数器变化一并回滚（与 ACE 的容量拒绝相同的原子语义）。
9. **轮末选优**：与 ACE 完全相同，验证集标量分加 `strict-best`。

### 3.2 参数（运行前固定）

| 参数 | FiNER | AppWorld | 说明 |
| --- | --- | --- | --- |
| 轮数 | 2 | 1 | 与 ACE 正式配置一致 |
| 回归集大小 k | 8 | 2 | AppWorld 每次回放是一整条多步轨迹 |
| 回归判定 | `exact` | `after_only` | 见 3.1 第 5 步 |
| 重试次数 | 1 | **0** | AppWorld 重试需要在上游提示词之外加反馈消息，为保持上游提示词逐字不变，不重试 |
| 防记忆 n-gram | 8 | 8 | |
| 实例数值过滤 | 开 | 关 | AppWorld query 里的数值多为任务参数，不是标注 |
| 回放调用上限 | 6,000 | 100 | 只是安全阈值 |
| 随机种子 | 20261201 | 20261201 | 回归抽样与随机接纳都用它 |
| 模型、解码、上下文、容量、求解器提示词、Reflector/Curator 提示词 | 与现有条件完全相同 | 同左 | |

FiNER 协议相对原正式 ACE 协议只放宽了三个预算上限（重试会增加 Curator 调用）：`max_learning_calls` 320 → 480，`max_evidence_reads_total` 60 → 120，`max_run_seconds` 8 h → 24 h。行为参数一个都没改。

### 3.3 信息隔离

- 回放和回归只用训练题；训练集本来就允许读取逐题反馈和标准答案。
- 验证集仍然只向学习器暴露单个标量。
- 测试集（包括 `test_ext`）在 `freeze` 写出全臂屏障之前，代码层面无法评测；屏障写出后也不能再训练任何臂。
- 回放走的是与评测相同的求解器提示词，但不登记为训练证据，学习角色看不到回放轨迹本身，只看到第 6 步列出的摘要。

## 4. 实验设计

### 4.1 FiNER 条件

| 臂 | 设置 | 回答的问题 |
| --- | --- | --- |
| `rv_ace` | 完整方法 | 主方法 |
| `rv_no_regression` | k = 0 | 回归检查是否必要 |
| `rv_no_retry` | 不重试 | 带失败信息重试是否有用 |
| `rv_no_filter` | 关闭防记忆过滤 | 过滤是否在挡掉实例记忆 |
| `rv_random` | 不做过滤和回放；每笔进入门控的事务以 `rv_ace` 实际接受率为概率随机提交（固定种子） | **最关键的对照**：区分“回放挑出了更好的更新”和“更新变少就更好” |

`rv_random` 的接受率只来自 `rv_ace` 的训练记录，代码在 `rv_ace` 完成后自动读取。

已有的 6 个冻结产物（baseline、ace、mce、ace_no_reflection、ace_rewrite、mce_fixed_skill）不重新训练，只在本研究中重新评测（见 4.3）。

### 4.2 第二个留出集 `test_ext`

FiNER 正式研究只用了 train 前 40 题、val 前 20 题（按 seed 42 / 43 打乱后的顺序）。`test_ext` 定义为打乱顺序中剩下的题，再去掉：

1. 问题文本与正式 train/val 任一题相同的；
2. 早期 API 阶段 pilot/smoke 用过的（按源顺序取的 train 前 40、val 前 20）；
3. 与官方 test 问题文本相同的；
4. `test_ext` 内部的重复题（保留第一题）。

问题身份与 `scripts/prepare_finer.py` 一致，都是“空白折叠后的问题文本的 SHA-256”。`init` 会算出具体题号写进 `plan.json`，并打印每一类排除的数量，上限 240 题。

### 4.3 旧产物的重新评测

旧产物在本研究里用同一台服务器、同一套客户端设置，在 test 和 `test_ext` 上重新评测。所有比较都在同一次运行环境内配对。`register-old` 会核对产物摘要与 `results/finer/scores.csv` 一致，`analyze` 会报告重新评测的 test 分数与已发表逐题结果的一致率，这本身也是一次确定性检查。

### 4.4 AppWorld

只跑完整 `rv_ace`：阶段一训练加 30 题 dev 选优，阶段二 150 题测试。切分、种子、分片、上下文溢出裁剪器都与现有三个条件相同，与 `results/appworld/paired_test_tasks.csv` 中的 Baseline、ACE、MCE 逐题配对。

阶段一里，所有求解器调用（训练 rollout、回放、验证）在上下文溢出时会使用与阶段二相同的“仅溢出时裁剪器”；不溢出时消息原样发送。原 ACE 在这种情况下会直接中断，触发次数记在 `result.json` 的 `stage1_context_trims` 里，需要在论文中披露。

### 4.5 预先登记的假设与分析

| 编号 | 假设 | 检验 |
| --- | --- | --- |
| H1 | FiNER 上 `rv_ace` 准确率高于 ACE | 逐题配对 percentile bootstrap，10,000 次，seed 20261123；test、`test_ext`、合并三列分开报告 |
| H2 | `rv_ace` 高于 `rv_random` | 同上 |
| H3 | AppWorld 上 `rv_ace` 的 TGC、SGC 不低于 ACE，40 步超时不多于 ACE | 场景级配对 bootstrap，20,000 次，只作方向性结论 |

消融比较：`rv_ace` 分别对 `rv_no_regression`、`rv_no_retry`、`rv_no_filter`。旧条件之间的比较也会在 `test_ext` 上重算，用来加强现有结论。

其他规则：

- 评测出错的题记 0 分，并报告数量。
- 所有区间都是探索性的，不做多重比较校正。
- 结果无论正负都如实报告，不根据测试结果改任何参数、提示词或规则。
- 次要指标：接受率、各类拒绝原因、重试使用与成功次数、最终 playbook 字节数与条目数、回放调用数。

bootstrap 实现见 `rv_stats.py`，与论文表格背后的 `scripts/analyze_local_results.py` 和 `summarize_results.py` 逐位一致，单元测试会核对。

## 5. 成本估算（量级，以实际运行为准）

**FiNER**（参照：原 ACE 约 305 次请求、43 分钟，2 轮 × 40 题 = 80 次更新）

- `rv_ace`：每次进入门控的更新约多 1 次源题回放和最多 16 次回归调用，加上重试，合计约 1,400～1,800 次单轮调用，约 1.5～3 小时。
- 消融：`rv_no_regression` 很便宜；`rv_no_retry`、`rv_no_filter` 与 `rv_ace` 相近；`rv_random` 与 ACE 相近。
- 评测：11 个产物 × (100 + `test_ext`) 题，单轮调用，约 1～2 小时。
- 合计约 6～10 GPU 小时，两张卡并行可减半。

**AppWorld**（参照：ACE 阶段一 1,330 次生成 / 11.3M tokens；阶段二 3,741 次 / 37.8M tokens）

- 阶段一：12 次更新 × 最多 3 条回放轨迹（源题 1 条 + 回归 2 条），额外约 700 次生成，合计约 17～20M tokens。
- 阶段二：约 38M tokens。
- 合计约 55～60M tokens，约为之前三个条件总量（148.5M）的 40%。

## 6. 运行步骤

以下路径以同事机器为准：

```bash
ROOT40K="/home/linjiasu/Generative Artificial Intelligence/rsi-context-project-40k-v1"
PY="$ROOT40K/.venv-appworld/bin/python"
cd <本仓库的检出目录>            # 下面所有命令都在仓库根目录执行
git pull
```

如果仓库检出目录不是 `$ROOT40K`，`data/finer` 不会随 git 下来（被 `.gitignore` 排除），需要先链接过来：

```bash
mkdir -p data && ln -s "$ROOT40K/data/finer" data/finer
```

`load_examples` 会按 `manifest.json` 校验文件哈希，数据不一致会直接报错。

### 阶段 0：离线测试（不需要 GPU）

```bash
PYTHONPATH=src $PY -m pytest tests/test_rv_ace.py -q      # 应为 27 passed
```

### 阶段 1：FiNER 预登记、确定性自检、试跑 `rv_ace`

先启动两张卡的模型服务。可以用 AppWorld 编排目录里的 `launch_services.py`（端口 8768 = gpu0 / A100，8766 = gpu1 / A800），也可以按原 FiNER 正式研究的方式启动。客户端会核对服务器的模型、修订号、上下文长度、生成协议，不一致会直接报错，不会悄悄跑错配置。

```bash
S=runs/rv_ace_finer_v1
$PY experiments/rv_ace/run_finer.py init --study $S \
    --provider-template "$ROOT40K/runs/local_qwen3_formal_40k_v1/provider.json" \
    --max-requests 20000
# 记下输出里的 plan_digest 和 test_ext 题数

$PY experiments/rv_ace/run_finer.py selfcheck --study $S --base-url http://127.0.0.1:8768/v1 --tag gpu0
$PY experiments/rv_ace/run_finer.py selfcheck --study $S --base-url http://127.0.0.1:8766/v1 --tag gpu1

$PY experiments/rv_ace/run_finer.py learn --study $S --arm rv_ace --base-url http://127.0.0.1:8768/v1
$PY experiments/rv_ace/run_finer.py status --study $S
```

**决策点**：`status` 输出里需要同时满足：

- `selfcheck.pass` 全为 true；
- `stage1_gate.pass` 为 true，即 `rv_ace` 接受率在 10%～90% 之间。

接受率接近 0 说明 playbook 会是空的，方法退化；接近 100% 说明这道检验没有起作用。任一条不满足就停下，把 `status.json` 发回来，不要改参数重跑。

`learn` 中断后加 `--resume` 续跑。`--max-requests` 不能超过服务器的 `max_requests`；AppWorld 那套服务是 40000。

### 阶段 2：FiNER 正式运行

```bash
# 其余四个臂；rv_random 必须等 rv_ace 完成。两张卡可以各跑一个臂
$PY experiments/rv_ace/run_finer.py learn --study $S --arm rv_no_regression --base-url http://127.0.0.1:8768/v1
$PY experiments/rv_ace/run_finer.py learn --study $S --arm rv_no_retry      --base-url http://127.0.0.1:8766/v1
$PY experiments/rv_ace/run_finer.py learn --study $S --arm rv_no_filter     --base-url http://127.0.0.1:8768/v1
$PY experiments/rv_ace/run_finer.py learn --study $S --arm rv_random        --base-url http://127.0.0.1:8766/v1

# 冻结五个臂，写出全臂测试屏障；此后不能再训练
$PY experiments/rv_ace/run_finer.py freeze --study $S

# 登记 6 个旧产物（摘要必须与 results/finer/scores.csv 一致，否则报错）
OLD="$ROOT40K/runs/local_qwen3_formal_40k_v1"
for arm in mce ace_no_reflection ace_rewrite mce_fixed_skill; do
  $PY experiments/rv_ace/run_finer.py register-old --study $S --name $arm --workspace "$OLD/finer_$arm"
done
# ace 和 baseline 继承自父研究；如果 $OLD 下没有这两个目录，就用父研究的目录
PARENT="/home/linjiasu/Generative Artificial Intelligence/rsi-context-project/runs/local_qwen3_formal_v3"
for arm in ace baseline; do
  $PY experiments/rv_ace/run_finer.py register-old --study $S --name $arm --workspace "$OLD/finer_$arm" \
  || $PY experiments/rv_ace/run_finer.py register-old --study $S --name $arm --workspace "$PARENT/finer_$arm"
done

# 评测：所有臂都用同一张卡（gpu0），避免跨卡差异混进比较
for arm in rv_ace rv_no_regression rv_no_retry rv_no_filter rv_random \
           baseline ace mce ace_no_reflection ace_rewrite mce_fixed_skill; do
  for split in test test_ext; do
    $PY experiments/rv_ace/run_finer.py evaluate --study $S --arm $arm --split $split \
        --base-url http://127.0.0.1:8768/v1
  done
done

$PY experiments/rv_ace/run_finer.py analyze --study $S     # 生成 analysis.json / analysis.md
```

`register-old` 会打印 MCE 和 `mce_fixed_skill` 选中的 `best_iteration`，论文 §4.7 正需要这个数，请一并发回。

### 补充：个别题目失败后的修复（修订 1）

修订前的代码在两种情况下把一道训练题记成 `status=failed`（见 3.1 第 7 步）：回放拿不到可用结果，或者 Curator 的有界尝试全部给出无效提案。失败记录会阻止 `freeze`，而 `--resume` 不会重试失败记录，解码又是确定性的，所以重跑同一个臂只会重现同样的失败。处理办法是**记录一次修订，再用修订版代码补跑失败的那几道题**，而不是改参数重跑整个臂。

```bash
$PY experiments/rv_ace/run_finer.py status --study $S   # 先看哪些臂被打断、哪些题失败

# 1. 记录修订：plan.json 保持不变，修订内容写在 amendment.json
$PY experiments/rv_ace/run_finer.py amend --study $S

# 2. 只重跑有失败记录的臂；其余臂不受影响，不需要重跑
$PY experiments/rv_ace/run_finer.py learn --study $S --arm rv_no_filter \
    --base-url http://127.0.0.1:8768/v1 --retry-failed

# 3. 审计：确认哪些臂的规则路径与预登记完全一致
$PY experiments/rv_ace/run_finer.py audit --study $S
$PY experiments/rv_ace/run_finer.py freeze --study $S
```

- `amend` 在 `all_frozen.json` 存在之后拒绝执行；重复执行是幂等的，只有 `created_utc` 会变。
- `--retry-failed` 只把失败/中断记录改名为 `record.superseded_<修订号>.json`，逐题反馈缓存与回放缓存都不动，然后从原处续跑。它要求失败记录没有改动过 playbook、且下一条记录期望同一个摘要，否则拒绝（那种情况只能用 `--fresh` 把整个臂移到 `arms_retired/` 从头训练）。
- 修好的那几道题的观测值与一次干净跑完的结局等价，但**它们之后已经提交的题目保留原来的判定**：`audit.json` 里这些臂的 `same_rule_path_as_pre_registered` 为 `false`，论文中要如实说明。要得到完全单版本的产物，就用 `--fresh`。
- `audit` 的判据：没有未修复的失败记录、playbook 链连续、每条记录都有 `rv_decision.json` 且提交摘要与记录一致、`rejected_unverified` 都写了原因；通过时 `audit.json` 的 `pass` 为 `true`。四个在修订前正常跑完的臂应显示 `same_rule_path_as_pre_registered: true`——修订版只替换了原先会产生失败记录的分支，因此这些臂的判定不可能改变。

### 阶段 3：AppWorld

是否进入阶段 3，**只看阶段 1 的训练与验证信号决定，不看 FiNER 测试结果**，避免选择性报告。

```bash
B=runs/rv_ace_appworld_v1
$PY experiments/rv_ace/run_appworld.py init     --base $B
$PY experiments/rv_ace/run_appworld.py offline  --base $B    # 0 次模型调用；检查快照源码、切分、提示词、tracker 字段
$PY experiments/rv_ace/run_appworld.py selfcheck --base $B --gpu gpu1 --launch
$PY experiments/rv_ace/run_appworld.py stage1   --base $B --gpu gpu1 --launch   # 训练 + 冻结
$PY experiments/rv_ace/run_appworld.py stage2   --base $B --launch              # 双卡 150 题
$PY experiments/rv_ace/run_appworld.py analyze  --base $B
```

- 编排脚本默认取 `experiments/appworld_formal_retrain/plan.json` 里 `base_dir` 下的原 `run_experiment.py`，也可以用 `--orchestrator` 指定。
- `--launch` 表示由脚本启动并在结束时关闭两张卡的服务；服务已经在跑就去掉它。
- `stage1` 中断后加 `--resume` 续跑。

### 需要发回的文件

```bash
cd runs/rv_ace_finer_v1 && tar czf ../../rv_ace_finer_results.tgz \
  plan.json plan_digest.json selfcheck_finer_*.json status.json analysis.json analysis.md \
  arms/*/result.json arms/*/evaluation_*.json old/*/result.json old/*/evaluation_*.json \
  arms/*/learning/epoch_*/item_*/rv_decision.json arms/*/learning/best/playbook.md && cd ../..
cd runs/rv_ace_appworld_v1 && tar czf ../../rv_ace_appworld_results.tgz \
  plan.json offline_checks.json selfcheck_appworld.json all_frozen.json analysis.json analysis.md \
  runs/rv_ace/result.json runs/rv_ace/evaluation_*.json \
  runs/rv_ace/learning/epoch_*/item_*/rv_decision.json runs/rv_ace/learning/best/playbook.md && cd ../..
```

`rv_decision.json` 记录了每次更新被接受或拒绝的原因，论文里要从中挑被拒绝的规则做定性分析。

## 7. 实现说明

| 文件 | 内容 |
| --- | --- |
| `rv_ace.py` | `RVConfig`、`ReplayGateMixin`、`RVACELearner`（FiNER）、`RVAddOnlyLearner`（AppWorld）、`summarize_decisions` |
| `rv_stats.py` | 与论文一致的两种配对 bootstrap |
| `run_finer.py` | FiNER 全流程：预登记、自检、训练、冻结屏障、旧产物登记、评测、分析 |
| `run_appworld.py` | AppWorld 阶段一训练与冻结；阶段二复用原编排脚本的分片评测与合并 |
| `../../tests/test_rv_ace.py` | 27 条离线测试，使用确定性伪模型，0 次网络请求；含修订与修复路径 |
| `AMENDMENT-1.md` | 修订 1 的正式记录（原因、改动、不变的部分、修复步骤） |

- **代码放在 `experiments/rv_ace/`，不放进 `src/rsi/`**：`rsi.runner.implementation_hashes()` 会哈希 `src/rsi/*.py`，在那里加文件会改变已登记正式研究的实现身份，导致它的 `verify` 失败。新代码只继承现有类、不修改它们，有一条测试专门检查这一点。
- 每笔事务写一份 `rv_decision.json`，内容包括：源题前后得分、回归题 id 与结果、防记忆命中、每次尝试的拒绝原因、最终判定、回放与主 rollout 得分是否一致。被拒绝的事务会把 `update_outcome.json` 改写为 `rejected_verification` / `rejected_random`，并保留 Curator 提案的摘要。
- 回放结果按（题目，playbook 摘要）缓存在 `learning/rv_replay/`，断点续跑不会重复调用。
- 单元测试覆盖了以下情况：
  - 修好源题的更新被接受，没修好的被回滚；
  - 做对的源题被做坏时拒绝；
  - 回归检查拦截破坏旧题的更新，k = 0 时放行；
  - 重试拿到的反馈只含训练信息，可以成功，输出无效时拒绝；
  - 防记忆过滤发生在任何候选回放之前；
  - 只改计数器时不进入门控；
  - 容量拒绝原样透传，并通过 ACE 自带的续跑审计；
  - 中途崩溃后续跑，判定逐项相同；
  - 随机接纳在固定种子下可复现，且从不回放候选；
  - AppWorld `after_only` 的语义，以及 AppWorld 拒绝重试；
  - bootstrap 与原脚本一致；
  - `test_ext` 的排除规则；
  - 冻结屏障之前不能评测，之后不能训练；
  - 分析脚本在合成数据上的输出。

## 8. 风险

| 风险 | 应对 |
| --- | --- |
| AppWorld 上 14B 模型很少能把失败题完全做对，接受率接近 0，playbook 为空 | 用单元测试通过比例作为部分得分（未成功的任务最高 0.999）；阶段 1 先看接受率。若仍接近 0，这本身就是要报告的结论 |
| 回放验证偏向“只修好源题”的过拟合规则 | 回归检查、防记忆过滤和 `test_ext` 留出评测共同约束 |
| 两张卡之间的贪婪解码结果不同 | `selfcheck` 分卡运行并比较；评测统一放在 gpu0 |
| 成本超出预期 | 回放调用有上限；参数已固定，不在运行中调整 |
| 回放不确定，归因失效 | 阶段 1 的确定性自检；`rv_decision.json` 中的 `replay_matches_rollout` |

## 9. 对论文的影响

- 标题建议突出方法，例如 *Verify Before You Remember: Replay-Gated Context Evolution for Self-Improving LLM Agents*。
- 方法部分新增一节写 RV-ACE；现有的 ACE / MCE 对比改为“复现的基线”。
- 实验部分新增：RV-ACE 主结果、FiNER 消融表、`test_ext` 结果、接受率与拒绝原因统计、被拒绝规则的定性例子。
- 现有关于“知识形态”“meta 层未产生修订”“Reflector 贡献未确立”的分析保留，作为提出 RV-ACE 的动机。
