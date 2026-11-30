# AppWorld ACE：顺序对话输入修订

本副本只用于隔离验证，不覆盖原正式项目或先前实验。修改前的源码、配置、测试和提示已归档于外层 backup_before_changes.tar.gz，并逐项核对 SHA256。

学习角色使用 appworld-upstream-conversation-add-only-v2，训练反馈协议为 upstream-conversation-v1。它与之前 exact-core-paged-v1 的角色输入和缓存身份不同，必须使用新的工作目录和独立账本。

Reflector 和 Curator 沿用固定上游 9f3e92155345a9159f3a8b25abc334eeca05b545 的完整提示。提示末尾直接附按时间顺序排列的求解消息：初始提示、助手正文和 Python 代码、执行输出。上游的 [0]、[1] 只是消息序号，所有正文就在该位置，不需要查表。角色输入没有 code_table、step_table、observation_previews 或分页接口。Curator 接收 Reflector 原始返回文本；反思和操作输出仍遵循上游 JSON schema。

新的训练执行会保存实际初始求解消息和每一步实际执行的助手文本。原始训练证据仍独立存档；学习角色不接收其索引视图。非训练记录、未注册任务、缺失助手文本、代码与文本不一致时拒绝继续。

观察采用上游每条 20000 字符的截断规则，并保留明确标记。历史采用上游默认 400000 字符算法：先替换旧观察，再移除旧消息；测试直接从固定源码提取纯方法进行比对。无法继续缩短的异常输入会停止，避免上游潜在死循环。40K token 准入仍由本地客户端独立检查，预留 4096 输出；不会为通过准入继续暗裁参考、报告或对话。

对齐范围是学习角色的提示、展示和裁剪。求解器仍使用 matched 演示、Qwen3-14B、原步骤限制；知识初始为空，Curator 仍仅 ADD，容量严格限制为 12000 UTF-8 字节，无自动重试，strict-best 平分保留旧 best。保留本地最后一步观察：上游是在下一次生成前追加观察，因此其角色历史通常缺少最后一次执行输出。本副本不复制上游 GT 路径先 Curator、后生成评分报告的调用顺序；本地 Reflector 继续获得当前训练报告。上述差异意味着它不是整套论文实验复现。

scripts/prepare_ace_role_probes.py 仅离线渲染固定六题的两个角色输入，不含生成入口。旧训练记录没有保存初始消息，故从训练公开 specs、固定 matched 提示和当时知识重建，并核对任务和 context_digest；manifest 明确标注为重建。离线 Curator 请求保留历史反思原文，用于检查输入，不代表已生成新的原生反思。未来真正的学习链使用当次原生 Reflector 返回。

通过 PYTHONPATH=src 使用本副本，不要修改共享虚拟环境或做 editable install。准备请求可在原 verl310 环境只加载本地 tokenizer；真实模型调用需要独立的限定执行计划。当前离线准备不授权新生成，也没有启动 AppWorld。后续保持原 torch 2.9.0+cu128、transformers 4.56.2 及已核实的模型版本。
