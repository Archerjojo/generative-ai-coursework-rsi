# 本地 train/dev pilot 语义审查规则

版本：`local-pilot-semantic-audit-v1`；日期：2026-11-24。适用于修复后新登记的 Qwen3 本地预实验；不追认、覆盖或续写旧 pilot 的失败结论。本文只定义审查规则，不是运行结果或正式准入证明。

## 1. 两种结论分开记录

**实验与证据有效性**检查数据隔离、运行身份、证据保真、预算、架构和结果来源是否符合登记方案。泄漏、核心证据丢失、人工改写已评测产物、缺失运行阶段等问题会使相关实验无效或无法判定，并阻断准入。

**方法产物质量**检查模型生成的经验、skill 和 context 是否包含错误、无依据或不能泛化的知识。模型产生错误知识是需要测量和解释的方法结果，须原样保留；它本身不使一个执行正确、证据完整的实验失效。开发集不提升、候选差于基线、严格选择规则回退空库，也不是实验无效的理由。

现有正式入口要求独立 semantic approval 的 `decision=pass`。在本协议下，**pass 表示本次审查已完成且实验有效，不表示模型所有 claim 都正确，也不保证方法有效**。approval 必须链接审查报告及其 SHA256，并记录下表各维度。不得把质量表中的错误数量直接转换成 validity fail，或把格式/schema 通过称为知识正确。

| 维度 | 允许值 | 含义 |
| --- | --- | --- |
| `review_completeness` | complete / incomplete | 登记范围内产物、关键 claim、来源与运行阶段是否审查完毕 |
| `experiment_validity` | valid / invalid / undetermined | 本轮是否按冻结协议产生可解释、可追溯的结果 |
| `artifact_quality` | 各类 claim 数量及具体错误清单 | 支持、反驳、无充分依据、不适用的数量；不强制零错误 |
| `pilot_decision` | pass / fail | 仅在 review complete、validity valid 且全部自动检查通过时为 pass |

审查无法完成时先记录 `undetermined/incomplete`，在当前二值 approval 中写 fail 并列明待补证据；不能把未知记成通过。该 fail 表示暂不能准入，不表示方法没有研究价值。

## 2. 审查前冻结的对象

记录新 pilot 的 registry 路径和 digest、源码与 prompt 摘要、模型 revision、分词器、解码/输出协议、证据协议、数据划分与 task ID、预算、轮次、候选选择和停止规则。当前修复协议应为 `suppress_think_tokens_v1`、`strict_nonthinking_v1`、`exact-core-paged-v1`；具体值以该次 registry 为准。

审查范围是两个数据集的 baseline、ACE、MCE 六组。为每组列出完成状态、模型请求/缓存/失败情况及结果文件；为 ACE 列出 Generator、Reflector、Curator 轨迹与各候选 playbook；为 MCE 分别列出 meta skill、base engineering trace、context files、训练 rollout、候选开发集汇总分数和最终选择。skill 描述学习程序，context/playbook 向 solver 提供任务知识；不能把二者当作同一个对象。

同时审查生成过的候选与最终所选对象，明确标注 rejected、selected、empty-baseline、incomplete。中断候选可以审查并报告错误，但不能冒充完整学习轮次；最终保留空库也不能抹掉被拒候选及其成本。每个 artifact 记录路径、JSON pointer 或独立文件行号、内容 SHA256、生成调用/轮次、父 context digest、所用 train 证据和选择记录。

## 3. 证据优先级与使用范围

审查只使用冻结版本的公开定义及本次登记的 train 证据；本协议不授权额外模型调用、任务执行或读取其他 split。

1. **公开可调用 contract**：冻结 AppWorld 版本的公开 API 文档、路由签名、认证要求及对应 response schema；FiNER 的公开任务定义、完整标签集合及评分规范。记录版本、路径/行号或字段与 SHA256。
2. **本次 train 的直接观察**：登记 task ID 的完整 query、步骤代码与 observation、reference solution、官方 report、score/success，以及证据分页访问日志。每条引用指出 task ID、步骤与字段；reference/report 仅供获准的学习角色和审查者使用，不能进入 solver 提示。
3. **由上述证据得到的解释**：注明推导过程、适用范围和不确定性。单条失败轨迹中的模型猜测、assistant_text 或异常错误字符串，不能替代 API contract。

公开接口与内部共享 helper 不一致时，以 agent 可见、可调用的公开 contract 判断接口知识；把差异登记为环境/文档歧义并说明依据，不凭内部 helper 推定外部参数可用。真实 train 观察可证明该次调用的行为；单个响应没有某字段，不足以单独证明全局 schema 不含该字段。reference solution 是强监督证据，但具体 API 事实仍需对照公开 contract，不能将参考代码直接视为普遍唯一解。

证据冲突应保留双方引用并标为不确定；不得增加未登记执行来“试到正确”。只有影响任务语义、评分或执行一致性的环境歧义无法解释时，才将 validity 标为 undetermined。模型主张被清楚反驳且实验本身正常时，登记方法错误，validity 仍可 valid。

## 4. 逐 claim 审查模板

小规模 pilot 对所有候选和所选产物中的可执行或可核实主张逐条审查，尤其是 API 方法名、参数名/类型/必填项、响应字段、认证、分页、日期边界、副作用、任务要求、标签含义及错误归因。纯程序性建议可标为 strategy，并注明是否有训练支持；不把“建议检查文档”当作已验证的性能收益。复合句拆成原子 claim，重复主张可共用证据但要保留全部位置。

每条使用以下记录；不得只报告“人工看过”或只检查发现的两个已知例子。

```yaml
claim_id: "appworld_mce_iter1_rules_001"
run_registry_digest: "..."
dataset: "appworld"  # 或 finer
method: "mce"       # 或 ace / baseline
stage: "iteration_001"
artifact_path: "runs/<new-pilot>/.../bundle.json"
artifact_sha256: "..."
artifact_pointer: "/files/rules.md"
text_line: 10       # 指解码后的文本行号；JSON 文件可另记物理行号
selection_status: "rejected"  # selected / empty-baseline / incomplete
claim: "原样摘录的单条主张"
claim_type: "api_parameter"    # response_field / auth / side_effect / label / diagnosis / strategy 等
importance: "actionable"      # 或 explanatory
sources:
  - kind: "public_contract"
    path: "vendor/.../apis.py"
    sha256: "..."
    locator: "function name / line / JSON pointer"
    supports_or_contradicts: "contradicts"
  - kind: "train_observation"
    task_id: "登记的 train ID"
    episode_path: "runs/<new-pilot>/.../episodes/train/...json"
    sha256: "..."
    step: 10
    field: "trajectory[9].observation"
    supports_or_contradicts: "supports"
assessment: "contradicted"    # supported / insufficient / not_applicable
explanation: "说明 contract、观察和主张的关系，限定可推导范围"
validity_impact: "none_method_error" # 或 protocol_violation / evidence_missing / environment_ambiguity
reviewer: "审查者标识"
```

质量表汇总每组的 supported、contradicted、insufficient、not_applicable 数量；另列错误是否存在于最终所选对象、是否有对应 solver 失败证据。没有逐题因果证据时，只能说“可能影响”，不能声称该错误导致开发集降分。计数不是独立样本或显著性检验。

## 5. train/dev/test 隔离

- train allowlist 由新 registry 固定。学习角色只能读取其协议允许的 train 核心监督及有界 observation 分页；完整原始记录、分页内容哈希/offset/length、实际访问与拒绝均留审计。ACE 与 MCE 使用同等证据范围。审查可用完整 train 证据核实模型漏读、误读或幻觉，但不能据此人工补写 artifact。
- dev（代码中常写 val）只执行冻结的评测和候选选择。学习器、语义审查者用于产物质量判定的输入只含预注册汇总分数与不含题目内容的运行状态；不读取 dev 的 query、标签/reference、逐题轨迹、预测或官方逐题报告来写经验、解释具体 claim、选择修补点。dev 逐题资料由评测器封存，不能回流到 learner 或 artifact。若另需开发集错误分析，应在学习/选择冻结后另行登记范围，不能用于本轮回写。
- pilot 不读取任何 final/test 内容，不做最终评分，不调用 freeze 或正式研究的最终评测入口。只允许核对不含内容的隔离状态、计数和访问日志。静态 API 源码和公开 schema 是任务环境定义，不等于任何 test 任务的私有数据。
- 历史 API、本地旧 pilot 和 remediation 产物可作为已知缺陷/规则来源，但不得作为本次模型训练数据、重用的学习 artifact 或新性能样本。容量检查如单独使用已登记历史 train 样本，只报告容量用途并隔离于本轮学习和成绩。

## 6. 有效性阻断与方法错误的处理

以下任一项未解决，validity 为 invalid 或 undetermined，pilot 不通过：非 train 内容回流；solver 获得 reference/report/标签；核心监督或代码丢失、静默截断、分页不能还原；登记模型/源码/协议/数据/预算与实际不符；失败或中断被覆盖成成功；缺少必需角色/轮次/评测/账本；人工修改已生成或已评测 artifact；根据人工语义偏好替代已登记 dev 选择；错误解析、环境或评分异常无法解释；审查缺少关键 artifact 或证据来源。

以下情况本身不阻断有效实验：错误 API 名称/参数/返回字段、错误标签知识、无依据诊断、模型没有主动补读有用 observation、学习程序与 context 混淆、候选无提升或退步。把它们作为方法错误或机制表现报告；同时检查是否由接口/证据工程故障造成。若完整证据可用、角色和运行均符合协议，错误仍归于方法产物质量，保留原始内容和冻结选择结果。

不得人工修补学习 artifact 后沿用原分数。不得按错误数量事后删除不利候选、改选择规则或重跑到提升。若决定改 prompt、证据呈现、解析器、模型或方法，先写明修订原因，登记新的独立身份与固定预算，再运行受影响的完整学习/评测；旧 run 和审查结论保留。仅发现事实错误不自动触发新一轮试验。

## 7. 最终审查报告与 approval

报告应依次列出：registry 与实现/模型身份；六组完成情况；预算、容量与输出协议异常；train-only 证据保真和访问隔离；ACE/MCE 角色及产物来源；逐 claim 清单与质量汇总；严格 dev 选择的结果（含空库回退）；validity 结论和未解决项；final/test 未读取的证据及局限。

approval 应绑定本次 registry digest、自动 snapshot、报告路径/SHA256和本规则版本；可增加 `review_completeness`、`experiment_validity`、`artifact_quality` 说明字段。`decision=pass` 的必要条件是全部自动检查通过、登记流程完整、审查 complete 且 validity valid。产物错误必须在相同报告显式披露，不能写成“所有知识正确”。正式实验仍须单独登记；pilot 通过不会自行启动正式训练、冻结或测试。

## 8. 已知例子，仅用于校准审查口径

`runs/local_remediation_v1/followup/mce/checked_artifact.json` 的 `/files/rules.md`（提取后第 10、12 行）分别声称 `phone.search_contacts` 使用 `relationship_type`、`phone.show_profile` 可返回邮箱。公开定义 `vendor/ace-appworld/src/appworld/apps/phone/apis.py:230` 使用 `relationship`；`phone/apis.py:136` 的 `User:shortened` 响应与 `phone/responses.py:56` 不含邮箱。对应 train 文档/观察也支持这些接口定义，详见 `reports/local_remediation_semantic_audit_20261124.md`。

这是模型产物质量中的 contradicted claim 示例，不应人工改写旧 artifact，也不能仅据此宣布新的、尚未运行的 pilot 无效。新一轮必须审查其自身全部产物，不能把旧缺陷清单当成完整验收结果。
