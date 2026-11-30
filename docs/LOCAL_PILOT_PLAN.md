# 当前权威方案：新的 train/dev pilot（2026-11-24）

此前的 v3 已停止且 `approval=fail`；其结果、缓存、账本与错误产物全部保留，但不作为当前代码的准入 pilot。修复阶段已验证 Qwen3 非思考输出协议与完整分页训练证据；这些工程验证不算性能实验。当前目标是以新身份完成固定六组 train/dev pilot，然后自动结构审计和逐 claim 语义审查。正式研究和最终测试仍关闭。

## 固定范围与隔离

- 六组且仅六组：FiNER `{baseline, ACE, MCE}`、AppWorld `{baseline, ACE, MCE}`。所有运行使用本地 Qwen3-14B BF16 固定 revision `40c069824f4251a91eefaf281ebe4c544efd3e18`、贪心非思考模式、seed 42；AppWorld 统一官方 ReAct 执行器。
- FiNER 沿用 v3 的 seed-42 train / seed-43 dev 取样，4 train、8 dev。AppWorld 沿用完整场景取样，每侧 1 场景（各 3 个任务）。小样本只用于验证实现、反馈链与方法产物，不能支持统计显著或普遍效果结论。
- ACE 1 epoch、MCE 2 iterations；冻结权重。全组六臂共享最多 1,400 次实际生成，evidence-tool 子请求计入真实生成上限；每个 learner 另受 50 次逻辑学习调用、每个角色调用最多 6 次 evidence read、每臂最多 60 次 evidence read 限制。FiNER 单臂 30 分钟，AppWorld 单臂 60 分钟；串行执行，遇错停止，不重放已尝试的失败臂。服务最多 6 小时，单次生成 180 秒。
- 训练仅从 train 题、允许的训练参考/反馈学习。dev 只用于统一验证与汇总指标选择；优化角色不读 dev 标签/参考。仅从 train 和 dev 清单中构造身份。Pilot 文件、prompt、artifact、日志和账本不得包含 test 样例或测试成绩；入口没有读取 final/test、freeze 或评测操作。
- 所有六组使用 `suppress_think_tokens_v1`、`strict_nonthinking_v1`、`exact-core-paged-v1`；完整监督/code 等字段严格校验，观测文本只可经有界 train-only 页面读取，溢出报错而不丢弃历史。越过 32,768-token context guard 时停止该臂。
- 仅使用空闲的 GPU1/A800；启动时核对 UUID、可用显存、端口和身份。GPU0/A100 已有其他用户的计算进程，不触碰。服务单独绑定 loopback，限制 1,400 次生成，结束后精确停止并核对端口与 PID。

## 验收顺序

1. 先完成 `docs/LOCAL_PILOT_SEMANTIC_AUDIT.md` 中的规则及新 pilot 预注册，并通过离线测试。
2. 串行运行六组。任何生成、环境、容量或账本异常均保留证据并停止队列；失败不自动重跑，续做必须有明确新身份。
3. 对自动结构结果逐臂审查，核实 artifact 来源、episode/step 证据及 solver/context/skill 分离；逐 claim 对照冻结的公开 contract。方法自身生成的错误知识保留并报告为质量缺陷，不静默修复；它本身不使实验无效，也不能仅因分数没有提升阻止合格 pilot。
4. `approval=pass` 仅表示协议/数据/证据链有效、结构和语义审查完整且没有未解决的实验有效性阻断项，不表示每条模型知识为真或方法有效。自动/语义审批绑定 pilot registry 摘要和报告哈希后，才讨论另行登记正式研究。
5. 正式研究须独立注册所有十个选择臂。全部方法选定、产物冻结后才能解锁十四项 final test。当前 pilot 绝不读取 final/test。

**停止条件：** 本 pilot 最多六个臂、1,400 个真实生成、六小时服务、上述每臂时间上限、没有普通重试。完成后立即转为自动和语义审核；不因为分数相同/更低而扩样、加轮或另跑模型。若模型/样本/输出协议/学习视图必须变化，建立新 run 并保留旧结果。

**最终进度（2026-11-24）：** v4b六组完整，471次实际生成，14:48:25 UTC模型清理结束。自动与完整语义审查通过，审批 `reports/local_qwen3_pilot_v4b_approval.json`；pass仅表示证据与执行有效。FiNER所选开发3/8、4/8、5/8，AppWorld均2/3；知识错误与局限逐条保留。正式研究未登记，final/test未读取。本pilot到此结束，不追加轮次或重跑。

# v3验收结论（2026-11-24）

本轮终止于5/6组完整、AppWorld MCE interrupted；没有正式准入。完整证据与下一阶段边界见 `reports/local_qwen3_pilot_v3_outcome_20261124.md` 和 `RESUME.md` 顶部。v3不重跑、不追加协议修订。后文为运行前预定方案，保留供对照；不能把其中“运行中/通过后”的描述当作当前状态。

# v3 有限修订（2026-11-24，取代下方旧的运行身份）

v1/v2完整保留。v3六臂从独立目录、账本与缓存重新运行，1400次实际生成/6小时上限；样本、轮次、解码及context容量不变。新增学习角色的冻结权重/监督语义/skill与context职责协议；AppWorld训练反馈从raw仅压缩一次；全部角色统一使用Qwen最终后缀解析，raw及全部生成tokens保存。空最终后缀、未闭合最终think及截断拒绝。协议修订理由是已观察到的解析误拒与学习角色误解，不是追求正收益。登记摘要及来源见runs/local_qwen3_pilot_v3/registry*.json。

本轮不再追加协议修订或盲目重跑。全部六臂完成后做语义与结构联合审查，通过后才能独立登记正式实验。完整记录保留在STATUS/RESUME和各运行目录。下方800请求等为v1历史参数，不适用v3。

# Qwen3-14B 本地预实验方案（local-pilot-v1）

模型、数据与运行全部独立于旧API研究；不调用付费API、不读密钥。固定Qwen3-14B官方revision、BF16、单A100、Transformers/SDPA、非思考模式、贪心解码、seed42、总上下文32768、最多输出4096tokens，生成180秒、客户端240秒限时。旧API数据、失败、用量原样保留。

FiNER：seed42随机排序后train4，seed43排序后val8；不缩小官方标签集合。AppWorld：seed42选1个完整train场景和1个完整dev场景，各3任务，max_steps40、environment_seed123、matched提示。每个数据集比较baseline、ACE1epoch、MCE2iterations；ACE三角色、MCE外层skill/内层context及独立solver全部保留。统一验证主指标严格提升选择，平分保留原best。

每方法最多50个工程调用；本地预实验全部方法共享最多800次真实生成，FiNER单臂3600秒、AppWorld7200秒。服务器最多6小时。禁止普通失败重试；错误完整保留并诊断，任何改参数或视图均建立新身份，不改写旧结果。初始baseline和同输入可命中独立本地缓存，命中不算独立重复样本。

原始训练日志与优化器视图分开保存。FiNER移除重复prompt/raw，仅保留问题、标签、推理、预测、反馈；AppWorld保留全部步骤，长文本有显式省略标记，source哈希及省略字节数。单条最多8192bytes、一次MCE反馈列表最多32768bytes，超出最低结构则报错；完整模型输入仍做精确token检查，不静默截断。

进入正式实验的条件：六臂选择完整、无未解释格式/截断/上下文/环境异常；ACE存在有效reflector+curator和候选playbook；MCE两轮skill、base工程轨迹及context成套可审计；train/dev隔离及运行预算有效。预实验无提升不是失败。若基线满分或近零，先报告不确定性并扩大固定dev检查，不能查看final test选模型。需要改协议时先记录版本及理由。

本地正式身份、task IDs、代码哈希、训练视图、预算、轮数、消融和选择规则须在正式开始前登记。全部10臂选择完整并冻结后才能解锁14项最终测试。预实验入口没有final test操作；本阶段不调用freeze或最终评分。
