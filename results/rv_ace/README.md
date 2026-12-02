# RV-ACE 正式实验结果汇总（FiNER Stage 1–2 + AppWorld Stage 3）

本目录保存按 [experiments/rv_ace/README.md](../../experiments/rv_ace/README.md) 第 6 节完成的 RV-ACE 全部正式实验产物，对应 **FiNER（Stage 1–2）** 与 **AppWorld（Stage 3）** 的完整训练、审计、冻结与评测输出。

- 基础分支：PR #2（`rv-ace/replay-gate`，`9bd4ec6`）
- 冻结模型：`Qwen3-14B`（本地 vLLM BF16 / greedy `temperature=0, seed=42` / non-thinking / 40K context）
- 原始重日志（`runs/`、`*.sqlite3`、`episodes/`、`generations.jsonl`）按 `.gitignore` 规则不入库；本目录完整保留了 `experiments/rv_ace/README.md` 要求发回的全部结果文件，并补充了 `finer/{all_frozen,amendment,audit}.json`。

---

## 1. 一览与关键结论

| 研究 | 状态 | 核心发现（主比较 vs ACE） | 备注 / 合规披露 |
| --- | --- | --- | --- |
| **FiNER (Stage 1–2)** | 完成（5 新臂 + 6 旧产物重评 + `test` 100 + `test_ext` 187） | `rv_ace`: `test` 62.0%, `test_ext` 69.5%, `combined` 66.9%（vs `ace`: +2.0 / +0.5 / +1.0 pp；vs `rv_random`: +1.0 / +3.2 / +2.4 pp） | `rv_no_filter` 按 `amendment-1` 修复 3 题后完成；其余 4 个新臂与预登记代码路径完全一致（`audit.pass=true`） |
| **AppWorld (Stage 3)** | 完成（12 训练 + 30 Dev + 150 留出测试双卡评测） | `rv_ace`: Dev TGC 50.0%，`test_normal` TGC **34.7%** / SGC 20.0%（超时 10），`test_challenge` TGC 8.0% / SGC 4.0%（超时 18），`combined` TGC **21.3%** / SGC 12.0%（超时 28） | v1 在第 3/12 题 Reflector 上下文溢出；按与 Stage 2 对称的“仅溢出时裁剪 + `rejected_unverified` 容错”修复 `run_appworld.py` 后从零重跑 v2 完成（实际触发 0 次裁剪、0 次失败） |

---

## 2. FiNER（Stage 1–2）详细结果

完整输出目录：[`results/rv_ace/finer/`](./finer/)（详表见 [`finer/analysis.md`](./finer/analysis.md) 与 [`finer/analysis.json`](./finer/analysis.json)）。

### 2.1 预登记与确定性检查

- **Plan digest**：`5f45914f7a2fcdba57a63c40cbfe55ede3f7b0995cc2ffaf917554100818edf2`
- **数据集切分**：`train=40`、`val=20`、`test=100`、`test_ext=187`（从其余候选池中按预登记规则排除 `train:seen_in_learning_or_pilot=31`、`train:duplicate_within_test_ext=1`、`val:seen_in_learning_or_pilot=16`）。
- **双卡确定性自检**（[`selfcheck_finer_gpu0.json`](./finer/selfcheck_finer_gpu0.json)、[`selfcheck_finer_gpu1.json`](./finer/selfcheck_finer_gpu1.json)）：
  - `gpu0`：5 题 10 对，10/10 一致，`pass=true`。
  - `gpu1`：5 题 10 对，10/10 一致，`pass=true`。
  - 跨卡结果完全一致（`identical_across_servers=true`）。
- **Stage 1 Gate**：`rv_ace` 门控接受率为 **52.9%**（27/51），落在预登记区间 `[10%, 90%]` 内，`stage1_gate.pass=true`。
- **修订 1 与审计**（[`amendment.json`](./finer/amendment.json)、[`audit.json`](./finer/audit.json)）：
  - `rv_no_filter` 原在训练第 77/80 项因 3 条不可验证样本（1 次回归回放 `finish_reason="length"` `ProviderError`，2 次单条规则超 8,000 B 的 `ACEError`）中断；应用 `amendment-1` 后仅对这 3 条记录补跑并转为 `rejected_unverified`：
    - `epoch_001/item_00013`（`example_key="199"`, `stage="regression:12"`）：`replay_unavailable` (`ProviderError`)
    - `epoch_002/item_00034`（`example_key="32"`, `stage="curator"`）：`curator_output_invalid` (`ACEError`)
    - `epoch_002/item_00039`（`example_key="61"`, `stage="curator"`）：`curator_output_invalid` (`ACEError`)
  - 审计通过（`audit.json`：`pass=true`，`problems=[]`）；`rv_ace`、`rv_no_regression`、`rv_no_retry`、`rv_random` 的 `same_rule_path_as_pre_registered` 均为 `true`。
  - 全部 5 个新臂冻结于 `2026-12-02T07:33:11Z`（[`all_frozen.json`](./finer/all_frozen.json)）。

### 2.2 准确率与配对 Bootstrap（10,000 次，seed `20261123`）

| 臂 | `test` (100) | `test_ext` (187) | `combined` (287) | 评测失败数（按规则记 0 分） |
| --- | ---: | ---: | ---: | ---: |
| `rv_ace` | **62.0%** | 69.5% | 66.9% | 2（`test` id=`30`, `test_ext` id=`train:118`, `ProviderError`） |
| `rv_no_regression` | 65.0% | **73.3%** | **70.4%** | 0 |
| `rv_no_retry` | 58.0% | 66.3% | 63.4% | 0 |
| `rv_no_filter` | 62.0% | 70.6% | 67.6% | 1（`test` id=`27`, `ProviderError`） |
| `rv_random` | 61.0% | 66.3% | 64.5% | 0 |
| `baseline` | 34.0% | 47.6% | 42.9% | 0 |
| `ace` | 60.0% | 69.0% | 65.9% | 0 |
| `mce` | 58.0% | 64.2% | 62.0% | 0 |
| `ace_no_reflection` | **66.0%** | 72.7% | **70.4%** | 2（`test` id=`14`, `27`, `ProviderError`） |
| `ace_rewrite` | 57.0% | 59.4% | 58.5% | 0 |
| `mce_fixed_skill` | 58.0% | 64.2% | 62.0% | 0 |

关键配对差值（候选 − 参照，百分点 pp，95% percentile bootstrap CI）：

| 比较 | `test` Δ (95% CI) | `test_ext` Δ (95% CI) | `combined` Δ (95% CI) | `combined` +/− 题 |
| --- | ---: | ---: | ---: | ---: |
| `rv_ace` vs `ace` (H1) | +2.0 [-7.0, +11.0] | +0.5 [-5.3, +6.4] | +1.0 [-3.8, +5.9] | +27 / −24 |
| `rv_ace` vs `rv_random` (H2) | +1.0 [-5.0, +8.0] | +3.2 [-2.1, +8.6] | +2.4 [-1.7, +6.6] | +22 / −15 |
| `rv_ace` vs `rv_no_regression` | -3.0 [-9.0, +3.0] | -3.7 [-9.1, +1.1] | -3.5 [-7.3, +0.3] | +12 / −22 |
| `rv_ace` vs `rv_no_retry` | +4.0 [-1.0, +10.0] | +3.2 [-1.1, +7.5] | **+3.5 [+0.0, +7.0]** | +18 / −8 |
| `rv_ace` vs `rv_no_filter` | +0.0 [-5.0, +6.0] | -1.1 [-5.3, +3.2] | -0.7 [-4.2, +2.4] | +11 / −13 |
| `rv_ace` vs `mce` | +4.0 [-3.0, +11.0] | **+5.3 [+0.5, +10.2]** | **+4.9 [+1.0, +8.7]** | +24 / −10 |

### 2.3 论文所需附属信息

- **旧产物在原 `test` 上的复现一致率**（[`finer/analysis.json`](./finer/analysis.json) `old_arm_agreement`）：
  - `baseline`：published 34.0% = re-evaluated 34.0%（**100/100** 逐题一致）
  - `ace`：published 60.0% = re-evaluated 60.0%（**100/100** 逐题一致）
  - `mce`：published 58.0% = re-evaluated 58.0%（**100/100** 逐题一致）
  - `ace_no_reflection` (66.0%)、`ace_rewrite` (57.0%)、`mce_fixed_skill` (58.0%) 与已报告准确率完全一致。
- **论文 §4.7 所需 `best_iteration`**：
  - `old/mce/result.json`：`best_iteration = 2`，`validation_score = 0.9`
  - `old/mce_fixed_skill/result.json`：`best_iteration = 2`，`validation_score = 0.9`（两者在 `test` / `test_ext` 上逐题相同，Δ = +0.0）
- **FiNER 训练统计与成本**：
  - 5 个新臂训练总计 `3,229` 次请求 / `10,832,242` tokens（其中 `rv_ace`: 741 req / 2,503,058 tok / 4,844.6s）；
  - 11 臂 × 2 splits 评测总计 `4,257` 次请求 / `13,488,465` tokens；
  - **FiNER 全部训练 + 评测合计**：`7,486` 次请求 / `24,320,707` tokens（11 臂 × 287 题全部成功冻结评测，所有臂回放与主 rollout 得分一致 `replay_rollout_mismatches = 0`）。

---

## 3. AppWorld（Stage 3）详细结果

完整输出目录：[`results/rv_ace/appworld/`](./appworld/)（详表见 [`appworld/analysis.md`](./appworld/analysis.md) 与 [`appworld/analysis.json`](./appworld/analysis.json)）。

### 3.1 v1 中断原因与 Stage 3 代码修复（须在论文/报告中如实披露）

1. **v1 中断原因**：首次按原 `run_appworld.py` 跑 `runs/rv_ace_appworld_v1` 时，前 2 题完成（`afc0fce_1`、`afc0fce_2` 因未能改善源题或零修改均被门控正常决策，均 `rejected_verification`），运行至第 3 题 `afc0fce_3` 时，**Reflector 单条消息输入（含完整求解器对话历史）达到 124,165 字符 ≈ 38,825 tokens**，超出模型单次输入上限 `36,864` tokens（40,960 − 4,096）。原 Stage 1 仅挂了面向多轮对话列表的 `_fit_stage2_messages_to_context`，对单个 `user` 消息的 Reflector/Curator 原样返回、`actions=[]`，导致硬抛出 `ProviderError("Local context overflow")` 中断运行。
2. **代码修复**（不改 `src/rsi/` 与 FiNER 文件，全部局部于 [`experiments/rv_ace/run_appworld.py`](../../experiments/rv_ace/run_appworld.py) 及 2 条新增单测 [`tests/test_rv_ace.py`](../../tests/test_rv_ace.py)）：
   - `fit_role_messages_to_context` + `fit_stage1_messages_to_context`：仅在发生 `Local context overflow:` 时触发，严格保留 `=== FULL CONVERSATION HISTORY ===` 之上的逐字上游模板、题目 query、GT 代码、单测报告、playbook 与 reflection，仅对下方对话历史段依次执行超长 `Output:` 预截断 → 删略旧轮 `Output:` → 删略 demo 观测 → 丢弃最早轮次 → 二分尾截断；不溢出时逐字原样发送。
   - `make_appworld_resilient_learner_cls`：在局部子类中将 Reflector / Curator 的 `ProviderError` 或无效输出 `ACEError` 转为 `rejected_unverified`（`reflector_unavailable` / `curator_output_invalid` 等）并整笔回滚，避免单个样本异常中止整轮训练。
3. **干净重跑 v2**：从空库新建 `runs/rv_ace_appworld_v2` 全流程重跑，**全程 12/12 题顺利完成、`stage1_context_trims = 0`、`item_failures = 0`、`rejected_unverified = 0`**（原因：从 `afc0fce_1` 开始门控策略改变，使第 3 题轨迹未再膨胀到 38K+ tokens）。

### 3.2 预登记检查与 Stage 1 训练汇总（v2）

- **Plan sha256**：`d5cee00fe74f5702a838f58b2e489474741bf639c55a644afd06316c45b11e5a`
- **Offline 验证**（[`offline_checks.json`](./appworld/offline_checks.json)）：`OFFLINE_VALIDATED`，0 次模型调用。
- **确定性自检**（[`selfcheck_appworld.json`](./appworld/selfcheck_appworld.json)）：`gpu1` 上 2 题重复 2 次，2/2 逐字节与逐轨迹完全一致，`pass=true`。
- **Stage 1（`gpu1`，8,675s / ~145 分钟）**（[`runs/rv_ace/result.json`](./appworld/runs/rv_ace/result.json)）：
  - **门控统计**：12 题全部进入门控，**接受 7/12（58.3%）**，拒绝 **5/12**（`source_not_improved`: 2 次 [`afc0fce_2`, `60d0b5b_1`]；`regression`: 3 次 [`76f2c72_2`, `60d0b5b_3`, `d0b1f43_2`]），未验证 `0`，回放与主 rollout 偏差 `0`，回放轨迹调用 `41` 次。
  - **冻结产物**：Dev 30 题 TGC = **50.0%**，共 **9 条规则 / 3,843 字节**（[`runs/rv_ace/learning/best/playbook.md`](./appworld/runs/rv_ace/learning/best/playbook.md)，原 ACE 为 18 条 / 5,605 字节）。
  - 冻结屏障 [`all_frozen.json`](./appworld/all_frozen.json) 写入于 `2026-12-02T10:03:50Z`。

### 3.3 Stage 2 双卡测试与场景级配对 Bootstrap（20,000 次，seed `20261123`）

| Split | Arm | TGC (%) | SGC (%) | 40-step 超时数 | vs ACE ΔTGC (95% CI) | vs ACE ΔSGC (95% CI) | +/− 题 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `test_normal` (75) | `rv_ace` | **34.7** | **20.0** | **10** | **+6.7** [-2.7, +17.3] | +0.0 [-12.0, +12.0] | +7 / −2 |
| `test_normal` (75) | `ace` | 28.0 | 20.0 | 12 | — | — | — |
| `test_normal` (75) | `mce` | 30.7 | 12.0 | 20 | (+4.0 vs mce) | (+8.0 vs mce) | +9 / −6 |
| `test_normal` (75) | `baseline` | 28.0 | 12.0 | 20 | (+6.7 vs baseline) | (+8.0 vs baseline) | +10 / −5 |
| `test_challenge` (75) | `rv_ace` | 8.0 | 4.0 | **18** | -6.7 [-16.0, +0.0] | -4.0 [-12.0, +0.0] | +0 / −5 |
| `test_challenge` (75) | `ace` | **14.7** | **8.0** | 19 | — | — | — |
| `test_challenge` (75) | `mce` | 8.0 | 0.0 | 27 | (+0.0 vs mce) | (+4.0 vs mce) | +3 / −3 |
| `test_challenge` (75) | `baseline` | 10.7 | 4.0 | 22 | (-2.7 vs baseline) | (+0.0 vs baseline) | +1 / −3 |
| **`combined` (150)** | **`rv_ace`** | **21.3** | 12.0 | **28** | **0.0** [-7.3, +6.7] | -2.0 [-10.0, +4.0] | +7 / −7 |
| `combined` (150) | `ace` | **21.3** | **14.0** | 31 | — | — | — |
| `combined` (150) | `mce` | 19.3 | 6.0 | 47 | (+2.0 vs mce) | (+6.0 vs mce) | +12 / −9 |
| `combined` (150) | `baseline` | 19.3 | 8.0 | 42 | (+2.0 vs baseline) | (+4.0 vs baseline) | +11 / −8 |

- **AppWorld 总消耗（Stage 1 + Stage 2）**：
  - Stage 1：`1,807` 次请求 / `15,087,574` tokens
  - Stage 2 `test_normal`：`1,580` 次请求 / `13,828,837` tokens（gpu0: 868 req, gpu1: 712 req）
  - Stage 2 `test_challenge`：`1,957` 次请求 / `19,894,995` tokens（gpu0: 832 req, gpu1: 1,125 req）
  - **合计**：`5,344` 次请求 / `48,811,406` tokens。
- **H3 方向性评估**：`rv_ace` 在合并 150 题上 **TGC 与 ACE 持平（21.3%，32/150）**、**40 步超时少于 ACE（28 vs 31，所有臂最少）**，且用一半规则量（9 条 / 3,843 B vs ACE 18 条 / 5,605 B）在 `test_normal` 上取得 +6.7 pp 提升；但 `test_challenge` 为 −6.7 pp（`combined` SGC 12.0% vs ACE 14.0%），属于探索性差异，供论文如实分析（例如单轮训练集 12 题上 `after_only` 近似回归检查在 challenge 场景可能偏保守地拒掉了跨场景规则 `60d0b5b_3`、`d0b1f43_2` 等）。

---

## 4. 目录文件清单

- [`finer/`](./finer/)：对应 `rv_ace_finer_results.tgz` 全部 447 个文件，外加 `all_frozen.json`、`amendment.json`、`audit.json`（含 5 个新臂与 6 个旧产物的 `result.json`、`evaluation_{test,test_ext}.json`、全部分布的 `rv_decision.json` 与 `best/playbook.md`）。
- [`appworld/`](./appworld/)：对应 `rv_ace_appworld_results.tgz` 全部文件（`plan.json`、`offline_checks.json`、`selfcheck_appworld.json`、`all_frozen.json`、`analysis.json`、`analysis.md`、`runs/rv_ace/{result,evaluation_test_normal,evaluation_test_challenge}.json`、`runs/rv_ace/learning/epoch_001/item_*/rv_decision.json`、`runs/rv_ace/learning/best/playbook.md`）。
