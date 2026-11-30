# 当前本地项目验收

当前v3适用[课程要求与本地项目验收映射](PROJECT_ACCEPTANCE_LOCAL.md)，执行身份为 `runs/local_qwen3_formal_v3/registry.json`。下方检查表属于旧API流程，其中模型、金额、结果目录和打包入口不再适用于当前研究。

当前完成要求为10组有效选择、统一冻结、14项最终评估、真实`STUDY_COMPLETED.json`、独立`verify --completed`，再完成学习语义/来源审计、效果/消融/效率/失败分析、真实图表和项目ZIP。本地入口为`analyze_local_results.py` / `package_local_delivery.py`，详见[PACKAGING](PACKAGING.md)。本地API收费0，硬件/电费未估计。

课程英文论文和正式提交仍属课程要求，用户当前不委托这些工作；项目包不等于所有课程提交物完成。

## 历史API检查表（保留原文）

# 项目与实验交付检查

当前授权范围是完成项目和实验，不继续撰写论文。原课程任务书中的论文、身份与正式提交要求仍属于课程要求，但不作为本次项目包的完成门槛。`paper/`保留先前草稿，默认不交付；本项目不发送提交邮件。

| 项目要求 | 验收证据 |
| --- | --- |
| 方向一：执行、反馈、自我改进、验证 | AppWorld ReAct执行器、FiNER单次预测、独立ACE与MCE学习器 |
| 基线和两种改进 | ACE Generator/Reflector/Curator；MCE meta-skill和context engineering；效果以实际测试为准 |
| 方法对象清楚 | ACE playbook、MCE任务context、MCE engineering skill分别保存 |
| 数据与模型可追溯 | 固定数据源、哈希和去重审计；中转模型名及底层身份不确定性披露 |
| 已登记受控实验 | FiNER六臂、AppWorld四臂；共享任务接口与模型；v2身份、配置、ID和代码哈希 |
| 训练、选择、测试边界 | 训练episode、聚合验证选择、候选历史；全部选择完成后冻结，再开放最终测试 |
| 完整正式结果 | FiNER每臂100例；AppWorld每臂normal/challenge各三个完整场景、九项任务；合计14项评估 |
| 配对比较和消融 | 固定ID对齐、FiNER按例重采样、AppWorld按场景重采样；单学习种子和小样本限制明确 |
| 资源核算与中断保留 | 逻辑/API/缓存调用、分阶段token、失败未知用量、当前/旧尝试/全部开销；金额未知保持null |
| 结果报告 | `reports/EXPERIMENT_REPORT.md`、`summary.json`、三份CSV、完成结果图及证据哈希 |
| 复现与环境 | 安装步骤、依赖约束、数据准备、方法文档、研究协调与恢复说明 |
| 项目ZIP | 默认无需个人身份或论文；代码、配置、报告、完整实验审计证据；排除凭据和虚拟环境 |

是否完成以研究登记、所有完整选择、冻结记录、正式评估和分析哈希共同判断，不能用目录存在、进程退出或单个最佳验证分数代替。没有改进或出现负提升也是有效结果；中断或缺失实验标为待完成。

FiNER的100例测试是当前固定上游子集的全部测试例，不代表完整原始FiNER-139基准。AppWorld仅为事前选定的小规模场景。验证预实验、离线机制测试、官方训练参考解验收和真实模型最终测试分别报告，不相互替代。

默认完成包名为`生成式人工智能_项目与实验.zip`，未完成包名为`DRAFT_生成式人工智能_项目与实验.zip`。详细命令与校验见[PACKAGING.md](PACKAGING.md)。显式`--mode coursework`保留旧课程论文提交模式，须另行完成真实身份、论文及原任务书要求；本次不承诺该模式ready。
