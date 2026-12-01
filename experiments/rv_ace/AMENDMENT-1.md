# 修订 1：验证不可得时不提交

本文件记录 FiNER 正式运行开始之后对 RV-ACE 实现做的一次修订。`plan.json` 没有被替换（预登记方案仍然按原样生效），具体哈希写在研究目录的 `amendment.json` 里，由 `run_finer.py amend` 生成。

## 触发原因

五臂正式运行中，`rv_no_filter` 在第 77/80 项停住（`status=interrupted`），有 3 项训练题被记成 `status=failed`。两种不同的原因：

1. `epoch_001/item_00013`（训练 id=199）：一次回归回放时求解器陷入重复循环，输出被 `max_tokens=4096` 截断（`finish_reason="length"`），客户端按“响应不可用”抛出 `ProviderError`，异常逃出 `_update`，ACE 把该题记为失败（`error=ProviderError`）。
2. `epoch_002/item_00034`（id=32）与 `item_00039`（id=61）：playbook 收敛成一条 7,933 字节的规则 `b000001`，Curator 在其上继续追加内容，超过 `src/rsi/ace.py` 里单条规则 8,000 字节的硬限制，抛出 `ACEError("Invalid bullet content")`。这属于提案无效，不是 12,000 字节总容量的拒绝，于是两次有界尝试都失败，`ACEError("Invalid model output exhausted…")` 逃出 `_update`，同样记为该题失败。

这两种失败都不是 RV-ACE 特有的，而是上游 ACE 的语义：异常 → 该题失败；续跑不重试失败记录；`freeze` 要求所有题目完成。RV-ACE 让它们更容易出现——回放会增加求解器调用，防记忆过滤可能留下一条接近上限的单条规则——但根因在于“拿不到验证结果时没有定义行为”。

## 规则改动

**验证不可得 ⇒ 不提交。** 新增判定 `rejected_unverified`，与 `rejected_verification`、`rejected_random` 一样意味着 playbook 不变、计数器整笔回滚：

| 情形 | 记录的 `unverified_reason` | 是否重试 |
| --- | --- | --- |
| 回放抛出 `ProviderError`（输出截断、解析失败、传输失败） | `replay_unavailable` | 否 |
| Curator 的有界尝试全部给出无效提案 | `curator_output_invalid` | 否（重试本身已经用尽） |

- 不可用的回放按（题目，playbook 摘要）缓存在 `learning/rv_replay/`，标记为不可用，续跑时不再重复调用，因此续跑的判定与一次跑完相同。
- `rv_decision.json` 新增 `unverified` 字段，记录发生的阶段（`source_before`、`source_after`、`regression:<id>`、`curator`）与异常类名。
- `summarize_decisions` 新增 `unverified` 计数，`status` 的 markdown 表新增一列。

## 不变的部分

- 三个判定条件（防记忆、源题回放、回归检查）与全部参数没有改动：轮数、k、重试次数、n-gram、数值过滤、回放上限、随机种子、模型与解码配置都按 `plan.json`。
- 修订只替换了原先会产生 `status=failed` 的异常分支。修订前正常跑完的臂从未进入这些分支，因此它们的逐题判定与产物不可能改变；`audit` 子命令把这一点作为证据输出（`same_rule_path_as_pre_registered`）。
- `src/rsi/` 下的冻结实现没有改动，`run_finer.py` 新增的只是修订记录与修复命令。

## 修复步骤

见 `README.md` 第 6 节“补充：个别题目失败后的修复”。

要点：`amend` 记录修订 → `learn --retry-failed` 只把失败记录改名后补跑那几道题 → `audit` 校验链与判定 → `freeze`。修复后的臂在 `audit.json` 中 `same_rule_path_as_pre_registered` 为 `false`，论文中要说明：该臂的失败题目用修订版代码补跑，其余题目保留原判定；`--fresh` 是得到完全单版本产物的替代做法。

## 文件哈希

修订后的实现（`amendment.json` 的 `after` 必须与此一致）：

```
rv_ace.py    13b8e26e1a565675a78b8b89e15bb3433bd42a974de0d9725ffc990a645b4930
run_finer.py cce26741269b9c284d4ae633a903d95d1b9dfd4157a7494660e34e42fc906cde
rv_stats.py  1f4cc0ce2ea9c7b9b3504f473444b67ad71f1fb39abd1714a047b8cc85aa4594   (未改动)
```

`amend` 会重新计算并写入实际哈希；若与上面不一致，说明代码在记录之后又被改动过，必须先停下来核对。
