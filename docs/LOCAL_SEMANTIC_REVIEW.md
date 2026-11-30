# 当前本地研究的语义与来源审计方法

此说明用于新研究`runs/local_qwen3_formal_40k_v1`的项目审查，不是自动通过记录。原formal v3是两个继承选择的来源，其失败状态不变。执行/身份verify只证明协议和证据一致，不证明知识正确；语义审计也不能证明学习器对任意任务都正确。进行中训练草稿、旧pilot或其它轮次报告不能替代最终审查。

## 审阅对象与覆盖

以本轮registry digest、各臂result/frozen和实际选中artifact为准，列出全部10组；不能把训练末尾候选当成best，也不能把晚一轮skill与早一轮context拼接。基线或所选空上下文需显式说明为何没有学习claim可审，仍要核对其选择与冻结身份。

ACE审阅所选Playbook的section/content、每条规则及各细分claim，追溯其训练来源与必要演化链。MCE分别审阅所选CE skill和匹配context/retriever；skill包含工程步骤，不等于solver知识，二者可能有文本职责混淆。检索代码只作静态解释，不能为画图或审计直接执行任意生成代码。

对每组选中产物列出claim总量、已审数量、完整性、来源位置和分类。语义分类至少区分：与训练监督一致的局部经验、仍无充分依据的泛化、与权威训练label矛盾、错误归因、重复/无实质变化、组织或skill/context职责冲突。明确的错误允许保留并交付，条件是如实披露，而非人工修正知识以改善实验。

## 来源与更新链

- 只用登记train作为知识来源核对：题目/label/参考/官方反馈→保存训练view→模型反思/工程输出→提交候选→验证best→冻结artifact。val只允许汇总指标，test不用于支持规则或回写知识。
- 对来源和审计报告保存相对路径、SHA、所选artifact digest、审计时刻。稳定完成文件核对前后SHA；不覆盖任何已绑定报告。
- 区分源标注/题目本身缺陷和适配器失真。不能因模型金融直觉不同而重标固定数据，也不能把模型补造的placeholder解释称为源事实。
- 检查是否只是增加helpful/neutral计数、换例子或改写措辞；接受的操作不等于增加有效知识。Reflector计数是模型归因标签，不是反事实因果效用或独立正确次数。
- 对rejected_capacity核对双候选唯一错误、精确字节、整份旧库及计数回退；检查被拒绝候选是否包含必要纠错，旧知识错误是否因此保留。容量拒绝、候选错误次数与真实执行失败分报。

## 执行核验与MCE选择链的覆盖

`local_study.py verify --completed`是最终评估与身份门槛。当前ACE容量协议会重放训练事务并重建best；MCE主要检查身份、完成标志、分值范围、artifact类型、冻结摘要和最终ID，没有同等重建全部Meta/Base请求与严格best链。静态实现核对见`reports/local_formal_v3_mce_source_review_20261125_122129.md/json`，不能当实际候选来源已审完。

最终需独立核对四个MCE/mce_fixed_skill臂的全部实际候选：完整Meta history、prior-best files与训练rollout、固定首轮skill、Base动作与bundle、train/val汇总分、严格更优/平分留旧、selected和frozen匹配。Base动作静态重建文件变化，不执行生成retriever；再对实际所选skill/context进行逐claim语义与train来源审查。

`audit_local_execution.py`另核对生成/账本/缓存事件/训练角色响应和train来源，支持运行中草稿及严格final模式。它不替代上述MCE选择链或语义覆盖，也不能仅因元数据一致就证明规则正确。

## 结合效果而不过度归因

先完成所有选择和统一冻结，再读取官方最终分数做效果/消融/配对分析。训练中的逐题正确率使用不断变化的上下文，不能当独立测试收益。验证最佳分有选择偏差；小验证集可能偏好空上下文或噪声。候选落选且best为空时，最终测试只评价所选空上下文，不能证明落选知识的测试表现。

将主要语义发现与效果联系时只陈述证据支持的范围：例如“错误规则进入候选/被选中”“当前测试差异”，不要在没有反事实消融时断言某条错误导致全部损失，也不要因整体提升就称全部知识正确。已有消融只支持登记机制组合的对照，不能证明等算力因果优势。

最终交付review应绑定当前全10组完整审计、最终统计JSON、深入中文分析及实际审阅图表。该声明记录审查范围与责任，不是自动检测任意语义错误的保证。具体结构和校验以`scripts/local_delivery_readiness.py`为准；当前没有最终通过声明。

## AI辅助范围

项目使用AI辅助理解任务、编写和审查实验代码、配置与运行记录、汇总统计及中文解释。实验回答由固定本地Qwen3-14B真实生成；报告中的软件测试fixture不计入基准成绩。最终报告需说明上述范围、实际语义审阅的覆盖与局限，不虚构人工贡献或未进行的独立复核。本次不撰写课程论文或代提交。

## v3已完成的所选ACE审查与停止边界

`reports/local_formal_v3_finer_ace_selected_semantic_audit_20261125_124244.md/json`已覆盖实际epoch1所选7条、61正文句+7标题，绑定40train来源、52角色短引和342项SHA。机械覆盖完整但不能判语义通过；有明确训练监督反向及反例、未经验证泛化、重复和组织冲突。它的selected_complete_pending_global_freeze是该臂审阅范围，不是全局完成或ready。

`reports/local_formal_v3_ace_all_rule_deletion_audit_20261125_124130.md/json`说明第二轮一次容量纠错后remove全部6条被接受，11122B降0；不是rejected_capacity回退，不混作实际选中库，不据此断言分数损害。

v3于12:40:29在MCE Base输入预算前置检查中断，408生成全部完成、2/10有效选择、0/14最终测试，详见`reports/local_formal_v3_mce_token_guard_diagnosis_20261125_124947.md/json`。MCE第一轮验证0.70不能被当成完整选择或最终结论；第二轮没有候选。未来修订须新独立研究，全10组选中审查与最终冻结身份仍须重新绑定，不能把本轮局部审计或旧pilot填成全局完成。

独立执行审计工具的合成误通过复核见`reports/local_execution_auditor_independent_review_20261125_125207.md/json`；重复缓存事件和completed学习臂全部role/calls来源缺失已修，72项相关测试通过。合成测试stub官方验证器只为隔离新增工具分支，不代表真实未完成v3能过官方completed。

原输入预算修订提案位于父项目`reports/local_formal_v3_mce_input_capacity_revision_options_20261125_125229.md/json`。用户随后授权40K延续及两个已完成臂的有来源继承；当前新研究已登记并启动。采用40960总窗口和额外`concise-actions-v1` MCE任务提示，同用于MCE与fixed_skill；不采用typed容量停止作为完整两轮的替代。准入修订、两次失败预检、真实Base3局部EOS/JSON证据与纯资源压力测试的界限详见`CONTEXT_40K_CONTINUATION.md`。

继承ACE的实际artifact与原语义报告逐字身份已复核，342个来源SHA保持，报告为`reports/context_40k_inherited_ace_semantic_review_adoption.json`。此为同一产物的审查承接，不增加独立重复或独立语义评审数量；原发现的错误保留。其余所选产物仍需完整审查，全部10组在统一冻结后必须再绑定实际frozen身份。父MCE中断候选不继承，也不能据原0.70验证分填写新臂成绩。
