# 当前本地v3打包入口

本节适用于当前本地Qwen3正式研究；下方原文是历史API方案，不用旧`package_delivery.py`给本地结果标ready。完整验收见[PROJECT_ACCEPTANCE_LOCAL](PROJECT_ACCEPTANCE_LOCAL.md)。

## 先完成登记研究和真实最终分析

```bash
.venv-appworld/bin/python scripts/local_study.py verify --study runs/local_qwen3_formal_v3 --completed
.venv/bin/python scripts/analyze_local_results.py --study runs/local_qwen3_formal_v3 --final --plots --output-dir reports/local_formal_v3_analysis_final
```

本机`.venv`已有matplotlib3.11.2，无需更改正在运行的AppWorld或推理环境。独立机器可创建`.venv-analysis`并安装`-e '.[report]'`；final分析缺AppWorld时，通过既有`.venv-appworld`子进程执行同一官方完成核验。若核验不通过，不读取最终分数或生成最终图。

运行中只可使用默认草稿（不加`--final`），可加`--plots`，不读取最终分数，也不能产正式包。图表含独立SVG/PNG/PDF、精确chart_data、统计摘要和文件SHA；缺失不填0。不要给旧`run_study.py`传`--help`，它会启动历史实验。

## 补充执行与来源一致性审计

独立工具`scripts/audit_local_execution.py`核对本轮server生成元数据、SQLite账本、completion缓存事件、保存的训练学习角色响应及其train来源，不启动推理或执行生成retriever。它不解码求解器提示/回答，不读取val/test正文；默认草稿允许明确在途pending，不能称最终通过。

```bash
.venv/bin/python scripts/audit_local_execution.py --study runs/local_qwen3_formal_v3 --output reports/local_formal_v3_execution_draft_NEW.json
# 真实10/14完成后，使用新的输出路径：
.venv/bin/python scripts/audit_local_execution.py --study runs/local_qwen3_formal_v3 --final --output reports/local_formal_v3_execution_final.json
```

JSON旁保存中文Markdown，来源文件/完整日志前缀有SHA。该审计与完整语义审查、MCE history/选择链重建分别进行；记录的EOS/token由日志互相核对，不冒充重新分词/GPU观测。原始server生成日志不进项目ZIP，因此该工具的全量源审计运行在保留的原研究目录；不能宣称解压包即可执行同等核验。

## 再完成最终审查

研究执行完成不等于项目分析/审查完成。审阅全部10组实际选中artifact及训练来源，保存中文语义报告、深入实验分析与实际图表，按[LOCAL_SEMANTIC_REVIEW](LOCAL_SEMANTIC_REVIEW.md)披露覆盖、错误与局限。知识可以有错，不能伪造审查完成，也不手改知识以改善成绩。

完成研究后可生成新的待填写模板：

```bash
.venv/bin/python scripts/local_delivery_readiness.py draft --study runs/local_qwen3_formal_v3 --output reports/local_formal_v3_delivery_review.json
```

生成结果只是`status=draft`；所有审阅项pending，绝不会自动变为通过。当前已另存 `reports/local_formal_v3_delivery_review_DRAFT_20261125.json`，仅作进行中准备；最终必须用实际最终选中产物重建并核对摘要，不能复用未完成时的null/digest。

实际完成审查后，review记录须SHA绑定当前registry、10个所选artifact、全10组claim语义/来源覆盖（空产物显式说明不适用）、最终统计JSON、中文分析各必要主题、真实图表manifest及文件。报告可披露错误，不要求全部知识正确或效果为正。校验仅记录审阅者有证据支持的完整性声明，不自动证明任意知识真假。

```bash
.venv/bin/python scripts/local_delivery_readiness.py validate --study runs/local_qwen3_formal_v3 --review reports/local_formal_v3_delivery_review.json
.venv/bin/python scripts/package_local_delivery.py --study runs/local_qwen3_formal_v3 --review reports/local_formal_v3_delivery_review.json --output artifacts/local_formal_v3_project.zip
```

打包必须同时通过执行和交付审查门禁；输出是研究目录之外的新ZIP路径，不能覆盖已有包。归档核心最终审计报告、原统计、叙述与图表bytes并重核SHA，不在审查后重新画另一版图。额外来源附件只核验和保留路径/SHA引用，正文不归档，以免混入历史成绩。统计除生成时间外必须与当前核验结果完全一致。

## 内容与复现限制

保留登记源码快照、固定配置/依赖锁、数据来源、完整训练学习审计、非文本逐请求账本、最终官方ID/分数、最终审查和中文图表。排除权重、venv、凭据、论文、最终题目/参考/预测正文与其它历史成绩。不发邮件或代提交。

完整官方verify仍依赖外部数据、原绝对路径及绑定历史来源/修订证据；不能承诺解压即通过。以ZIP内`REPRODUCE.md`披露的边界为准。`delivery_ready`仅在所有已声明项目验收条件核验后产生，不代表全部课程论文提交物完成。

## 历史API方案（保留原文，不适用当前v3）

# 项目与实验打包

`scripts/package_delivery.py`默认采用`--mode project`，交付项目代码与实验，不要求姓名、学号或论文，不包含`paper/`。打包不会调用模型、发送邮件或提交作业。

实验和分析完成后，在项目根目录运行：

```bash
.venv/bin/python scripts/analyze_results.py
.venv/bin/python scripts/audit_learning.py
.venv/bin/python scripts/package_delivery.py --require-ready
```

完成包名为`生成式人工智能_项目与实验.zip`。若尚有未完成实验，`--require-ready`会拒绝生成完成包；省略该参数可生成明确标为未完成的`DRAFT_生成式人工智能_项目与实验.zip`，供检查代码与当前证据。`--output-dir`选择输出目录，`--overwrite`允许替换同名包。

## 完成门槛与内容

项目模式要求研究完成标记与当前登记一致、十个正式学习/选择臂均完成且冻结、14项最终评估与冻结身份匹配、全部登记ID覆盖完整、分析和源代码哈希一致。登记版本链必须闭合，各版本均须有代码和提示词哈希匹配的实现快照；登记或恢复记录引用的旧尝试须保留正确臂的身份与结果。学习机制审计须覆盖十个已完成臂，选中playbook、skill和context的哈希须与正式结果一致。最终分析的全局请求数和各状态数须与打包时的SQLite快照一致，因此实验结束后要重新生成分析和机制审计。缺失、部分或中断结果不能填成零分或完成。已知token、失败未知用量和金额未知状态须如实保留。该检查不要求论文或个人信息，也不能证明科学结论或作者贡献的真实性。

ZIP包含代码、测试、脚本、配置、文档、复现计划、公开FiNER准备数据、报告和实验审计证据。正式manifest、冻结记录、评估、学习轨迹、完成事件、旧尝试、提供商诊断和限制变更记录保留。历史实现快照内仅额外纳入九种已知ACE提示词文件名，保留登记的精确字节；不会纳入任意vendor文件。虚拟环境、顶层vendor源码副本、AppWorld安装、工具与缓存目录、凭据形态文件和临时文件排除；默认也排除旧论文草稿及其构建测试。解压后使用`scripts/setup_appworld.sh`重新准备锁定版本的完整AppWorld依赖，历史提示词快照用于核对登记哈希。

外部凭据文件第二、三行只用于在内存中扫描候选文件内容和文件名，值不输出、不复制。发现实际凭据或长`sk-`字面量时，打包终止并仅报告相对路径。候选符号链接被拒绝，外部凭据文件本身不进入ZIP。

SQLite通过只读源连接和在线backup API快照，包含已提交WAL事务，不直接复制数据库/WAL文件。每个快照通过`PRAGMA integrity_check`，以只读归档权限保存；30秒内无法取得一致快照则拒绝打包，原数据库保持不变。

`DELIVERY.json`记录完成状态和限制，`MANIFEST.sha256.json`记录其他成员的SHA-256和字节数。写入后检查ZIP CRC、精确成员集合和每项内容哈希；旁置`.status.json`记录整个ZIP和manifest的哈希。哈希证明打包字节一致，不替代对实验结论的审查。

## 可选旧课程提交模式

`--mode coursework`显式启用原课程提交包，包含旧论文，并额外要求真实组长姓名、学号和有效论文构建证据，例如：

```bash
.venv/bin/python scripts/package_delivery.py --mode coursework --leader-name '真实组长姓名' --student-id '真实学号' --require-ready
```

该模式使用`组长姓名_学号_生成式人工智能大作业.zip`命名，并检查论文源文件、引用文件、PDF、递归输入与图哈希、正文页数及未解决科学占位符。当前用户已取消论文工作，因此旧草稿只作历史材料，不作为本次项目实验交付的一部分，也不声明该模式已经可提交。
