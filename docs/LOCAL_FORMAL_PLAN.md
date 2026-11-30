# 本地正式实验固定计划：v3

当前权威轮次是 `runs/local_qwen3_formal_v3`，registry digest为 `1878be84b09d66447bf4531c8ae0a59d38bc9cf38f395df4cade15e450d6757e`。于北京时间2026-11-25 11:47独立启动，先前v2保留为interrupted，不是当前轮次续跑。状态会变化，接手先读[HANDOFF](../HANDOFF.md)，再用只读命令复核；不得重复launch。

v3 profile为`local-formal-v4-capacity-rejection`；registry.kind为`local-qwen3-formal-v2`，后者是格式标识。修订 `reports/local_capacity_rejection_amendment_20261125.json` 绑定前驱、29项源码与64项证据；递归锚定已批准pilot。完整新版pilot没有重跑，不能把容量probe称为完整pilot。旧版说明保存在 `reports/documentation_sync_20261125/before/docs/LOCAL_FORMAL_PLAN.md`。

## 方法与数据

| 数据集 | train | val | 最终测试 | 方法 |
|---|---:|---:|---:|---|
| FiNER | 40 | 20 | test100 | baseline、ACE、MCE、ACE去反思、ACE整库重写、MCE固定skill |
| AppWorld | 2完整场景/6任务 | 2完整场景/6任务 | normal/challenge各3完整场景/9任务 | baseline、ACE、MCE、MCE固定skill |

FiNER共同单次JSON分类，完整139标签，train seed42、val43。AppWorld共同官方ReAct执行器，scenario seed42、test_seed20261123、environment_seed123；每任务最多40步、环境100秒，匹配示例与重置方式。具体ID以registry为准，不重新采样。

ACE为共同Generator→Reflector→Curator→原子合并，FiNER2epochs、AppWorld1epoch；去反思与整库重写仅作指定消融。Playbook规范化文本去重不是embedding语义去重。MCE为Meta演化CE skill、Base依据prior-best训练轨迹构建context/受限retriever，2iterations；固定skill消融保留首轮skill继续工程context。solver不拿skill。两数据集不共享知识，不训练权重。

train题目、参考、反馈可进演化；val只返回汇总分；test在十组选择完成并统一冻结后才由最终评估器读取。严格更优才替换best，tie留先前对象；patience2；eval_workers1。候选与匹配skill/context全部保留，不因无提升追加尝试。

## 运行限制与容量协议

本地Qwen3-14B BF16 revision `40c069824f4251a91eefaf281ebe4c544efd3e18`，GPU1 A800 UUID `GPU-088300e0-f5e6-f36b-d0ae-9594318f7d28`；Transformers4.56.2 / PyTorch2.9.0+cu128 / SDPA，greedy、seed42、不思考并抑制151667/151668。loopback8766，不读密钥，无付费API。

32768总窗口、4096输出、学习对话预留4096；上下文产物12000 UTF-8字节，不能当12000 tokens。exact-core-paged-v1完整保留训练监督/代码，observation每页4096B；每逻辑角色最多6读、每臂60读，非法读取也耗预算。每请求精确token guard；接口可用不等于模型主动分页。

显式`capacity_policy=reject_update`：仅当两次Curator候选均结构合法、唯一错误是完整渲染容量超限，才拒绝整次更新，完整保留旧Playbook和计数，独立记`rejected_capacity`。拒绝不是更新成功，不截断、不拆操作、不人工改知识。格式、ID、单条大小、传输、预算等错误仍失败。保存双候选、摘要、精确大小和outcome，由正式门禁独立重放训练链。默认strict未取消，不回写旧v2状态。

每臂8小时；服务48小时；全批最多12000真实生成（包括证据子请求）。ACE/MCE学习器逻辑调用FiNER320、AppWorld60，与真实生成分开。单生成180秒、客户端240秒/连接5秒。同输入本轮共享确定性缓存；真实生成、缓存、逻辑工作量分别报告。

## 完成与监督

十组有效选择 → 统一冻结 → 十四项固定最终评估 → `verify --completed`及真实`STUDY_COMPLETED.json`。随后还需学习语义/来源审计、指标复核、深入中文分析、真实图表及项目包；工程完成标记不代替这些工作。

后台监督每30秒记录；子命令失败、失败/uncertain请求、服务退出、600秒无记录进展或时限到达即停止，无自动重放。结束只清理本轮创建的独立子进程组。不得操作Codex app-server、SSH、代理、转发、GPU0或其它用户服务。

先读本轮以下证据；PID是历史启动记录，操作前须重新核对owner/command/cwd/PGID：

- `launcher_receipt.json`、`launch.json`、`server_process.json`、`coordinator_process.json`：精确启动身份。
- `supervisor_status.json`、`supervision.jsonl`、`queue_status.json`：监督心跳、阶段和进度。
- `coordinator_events.jsonl`、`coordinator_logs/`、`supervisor_console.log`：执行结果与错误。
- `usage.sqlite3`、`server/generations.jsonl`：账本/生成证据；日常只读取status/usage，不展示未冻结dev/test内容。
- `all_frozen.json`、各臂`frozen.json`、`evaluation_*.json`、`STUDY_COMPLETED.json`：统一屏障和最终证据。
- `shutdown.json`：自有进程清理；核对实际端口/GPU/进程后才可声称服务退出。

需要停止时，核对本run的监督者后只向其确切PID发SIGINT；监督者清理自有子组。不得按名称广泛杀进程，不得因想刷新配置而重启健康服务。真失败先保存证据、区分原因再处理；如需改绑定代码，须新独立身份、修订与全十组选证据，不能拼接本轮baseline或checkpoint。

## 只读状态与交付入口

```bash
.venv/bin/python scripts/local_study_progress.py --study runs/local_qwen3_formal_v3
.venv-appworld/bin/python scripts/local_study.py verify --study runs/local_qwen3_formal_v3
```

8767只读进度页已切换v3；客户端19192映射未验证。网页存活、idle或身份valid不表示最终完成。本地分析/打包使用 `analyze_local_results.py` / `package_local_delivery.py`，详见[PACKAGING](PACKAGING.md)。旧API入口与报告只作历史。
