# 项目结构与本地离线实验流程

课程方向一：执行→反馈→改进→验证。当前轮次为`runs/local_qwen3_formal_v3`，本地Qwen3-14B BF16，只演化上下文与工程skill，不更新模型权重。先读[HANDOFF](../HANDOFF.md)，固定协议与状态入口见[LOCAL_FORMAL_PLAN](LOCAL_FORMAL_PLAN.md)。

## 学习对象与信息边界

```mermaid
flowchart LR
    T[训练任务与反馈] --> G[共同任务求解器]
    P[ACE Playbook] --> G
    G --> R[Reflector]
    R --> C[Curator局部更新]
    P --> C
    C --> A{结构与容量检查}
    A -->|接受| P2[候选Playbook]
    A -->|两次纯容量超限| P3[完整保留旧库和计数
独立记录容量拒绝]
    P2 --> V[验证仅返回汇总分]
    P3 --> V
    V --> B[严格更优才替换best]
```

ACE每条训练保存生成、反思、管理及更新前后哈希。去反思移除Reflector；整库重写替代局部delta。容量拒绝不是知识更新成功；其他真错误仍失败。规范化文本去重不提供语义正确性保证。

```mermaid
flowchart LR
    H[完整候选历史
训练和验证汇总] --> M[Meta-agent]
    M --> S[CE skill]
    B[prior-best context] --> R[train rollout]
    S --> E[Base-agent构建context]
    R --> E
    B --> E
    E --> F[规则与受限retriever]
    F --> Q[共同任务求解器]
    Q --> V[训练/验证评价]
    V --> H
    V --> C[严格选择匹配skill/context]
```

ACE Playbook与MCE context都是求解任务的外部上下文；MCE skill是构建context的方法，单独保存，solver不接收skill。固定skill消融保留首轮skill继续工程context。Base只用受限文件动作，不是任意shell/网络工具。

FiNER共同单次JSON分类，完整139标签；AppWorld共同官方ReAct执行器，匹配示例、工具、预算与重置。两数据集独立学习，不共享知识。train参考/反馈可以进演化；val只给汇总分；test只由统一冻结后的最终评估器读取。

## 当前协调与证据

```mermaid
flowchart TD
    A[登记29项源码/配置/来源/ID] --> B[串行执行10组选择]
    B --> C{选择均有效完整?}
    C -->|否| D[保留证据并停止
无自动重放]
    C -->|是| E[统一冻结所有匹配产物]
    E --> F[14项登记最终评估]
    F --> G[完成核验与真实标记]
    G --> H[效果/消融/成本图表
语义与来源审计]
    H --> I[中文分析与最终项目包]
```

| 当前入口 | 职责 |
|---|---|
| `src/rsi/local_server.py` / `local_client.py` | 固定本地生成、精确token guard、独立请求账本与缓存 |
| `src/rsi/local_runner.py` | 本地共同任务接口、反馈边界、选择和冻结测试 |
| `src/rsi/ace.py` / `mce.py` | 两种学习器、原子事务和候选历史 |
| `src/rsi/local_training_view.py` / `training_evidence.py` | 完整监督及train-only observation分页 |
| `src/rsi/appworld_env.py` / `finer.py` | 官方环境/评分与固定数据适配 |
| `scripts/local_study.py` | 本地登记、选择、统一冻结、评估及独立完成核验 |
| `scripts/run_local_study.py` | 串行队列与完整选择屏障 |
| `scripts/supervise_local_study.py` | 单次启动、预算/心跳/失败停止、自有进程清理 |
| `scripts/local_study_progress.py` | 独立只读进度页，不加载题目内容 |
| `scripts/analyze_local_results.py` | 统计草稿；完成后才开放final分数与配对分析 |
| `scripts/package_local_delivery.py` | 完成门禁、源码快照、审计证据和项目ZIP |

当前registry和source_snapshot是权威身份；旧API的`runs/FORMAL_REGISTRY.json`、`run_study.py`、恢复工具和旧分析/打包入口只作历史。不得将旧恢复箭头解释为当前轮次允许直接resume。轮次、缓存与账本各自独立，旧结果不拼接。

调用、token、时间和缓存必须分口径。phase日志只能合计`learning_and_validation`，不能伪造角色或学习/验证分项耗时。单seed、小验证集/场景和模型/工具替换限制结论范围；实现测试通过不等于方法获益或学习知识正确。
