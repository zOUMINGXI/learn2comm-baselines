# 给baseline执行人的任务

先读README和FAIRNESS。prepare_upstream.py固定官方代码版本，各方法独立环境，按其README执行native训练。
本仓库提供模型目标、评测和报告接口。官方训练后端的Qwen3/LoRA适配需要实现及烟测。
当前没有已通过端到端测试的四方法8B训练封装。

| 方法 | 官方入口 | 必须保留 | 接手事项 |
|---|---|---|---|
| Absolute Zero | LeapLabTHU/Absolute-Zero-Reasoner | propose/solve、三任务、执行验证、原生奖励/TRR++ | Qwen3-Base/PEFT适配，旧9B FSDP dtype烟测失败，0更新 |
| R-Zero | Chengsong-Huang/R-Zero | 独立challenger/solver、原生多数伪标签、筛选与交替训练 | 8B适配，保留零合格课程记录。旧9B仅challenger一步，solver未训 |
| Agent0 | aiming-lab/Agent0的Agent0子目录 | 文本curriculum/executor、Python工具轨迹、ADPO、观察loss mask | 禁止用Agent0-VL。旧9B curriculum一步、executor未训 |
| SOAR | arxiv2601.18778、ssundaram21.github.io/soar | 真实student内循环、学习增益reward、RLOO teacher、promotion | 作者页未发现训练代码链接，需要论文复现 |

SOAR原生Llama-3.2-3B-Instruct/fail@128子集与8B统一四项区别明确记录。
grounding仅用独立训练池，排除MATH-500等测试。原文使用测试来源困难池的做法不能原样用于本对比。
不要用同名observation/机器人方法代替。

## 交付
- 上游commit、完整命令、环境锁、适配patch、训练配置、checkpoint远端位置。
- 3个seed的日志、各角色真实更新证据、成本分项。
- 每seed固定终点四项完整scores.json及samples.json，保留负向。
- native/PEFT匹配版差别、工具、额外数据与teacher。

先完成一轮propose→筛选→solver真实更新烟测。0合格课程如实记录，不能改阈值冒充原方法。
长训练预算待方法成本汇总后冻结，现可做环境、端到端烟测与RawBase统一评测。

## 共享8×H200
运行 python scripts/resources.py --mode train，只读当前显存。
建议至少2卡、每卡至少80GiB空闲作为BF16 LoRA训练保守起点，实际峰值须native烟测确认。
各后端显式调整并发模型数、vLLM KV比例、microbatch和gradient accumulation。
effective global batch、group size、序列长度、更新量、BF16保持协议。
有人进入导致OOM时保留失败成本，从完整checkpoint恢复，不自动杀其他进程。
8卡空闲可增并发及批处理，不能悄悄增加训练预算。
资源规划器仅给快照，训练使用各官方入口，尚无自动显存自适应训练封装。
