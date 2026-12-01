# 比较协议（2026-12-01 远端实查）

## 共同模型和初始化
正式底座为 Qwen/Qwen3-8B-Base，revision见 configs/comparison.json。普通Qwen3-8B是post-trained。
已有9B工程适配、κ/φ和标签不能作为8B初始化。

外部方法主比较从官方RawBase开始，LEARN2COMM从同一RawBase的完整初始化和META成本纳入统计。
内部Task/Rlearn使用同一bootstrap κ和Task-warm φ，该内部控制不能代替四项外部baseline。
如另做bootstrap共起点实验，双方加载完全相同bootstrap，单列共享初始化成本。本仓库没有发布内部adapter。

## 参数预算
PEFT匹配版采用r32、alpha64、dropout0、七投影LoRA，每adapter有87,293,952参数。
所有可训练角色分别记录参数量、同时驻留模型数、独立adapter数。
官方fullFT单列为native设置，不能写成与LoRA同参数量。
保留原方法奖励和优化器逻辑，硬件兼容改动逐项记录。SFT是本方法组成，不强行给所有baseline加同一种SFT。

## 训练量与完整成本
每次capability update为96 GRPO步/1536新回答，加32组件源码SFT步/512上下文。
主线三代共384 capability optimizer步/seed、4608新回答、1536 SFT上下文。
额外计算包括fresh8B bootstrap、E/R事实初始化、Taskwarm、候选筛选、
16条临时U1→GEN→U2链、开发效用评分、219匹配偏好/32步通信训练及每代课程生成验证。
16条META链共32 hybrid、49152新回答、16384 SFT上下文，是共享外层成本。
三个能力seed共享一个φ(seed190321)。报告共享一次成本与每条lineage增量，不能隐式除3或重复计3次。

当前原始账目分布在节点/阶段文件，某些owner同时执行Task/Rlearn/frozen-generator研究对照。
尚未可靠拆分单部署方法的累计训练输入tokens、生成tokens与GPUh。
旧9B registry的32M/64M上限不适用于当前8B，不能声称已严格同累计预算。
先完成原生可运行与成本日志，长训练前冻结匹配上限。不能简单要求所有baseline只跑384步。

分别记录proposer/teacher、solver、拒绝采样、工具观察、temporary student/meta、
训练效用评测、最终评测、失败尝试的输入输出tokens、实际更新和GPU占用。
报告相同累计预算点及原生训练终点。同硬件GPUh为补充，跨硬件比较同时列tokens、参数/算法差异。

## 统一评测
CruxEval-O800、MBPP+378完整增强测试、MATH-500500、AMC2340，四项分列，不汇总1718混合分。
greedy pass@1、4096输出tokens、BF16、无工具、enable_thinking=False、一次回答。
固定rows完整prompt和Base原生ChatML，EOS来自官方generation/config，不手加im_end stop。
保留截断和失败。仅开发集选checkpoint，public仅最后报告。
Agent0训练保留工具轨迹，无工具统一测试是迁移条件，可另报原生工具评测。

CruxEval历史开发已打开，GSM8K仅校准，最终53不使用。
三seed190321/190322/190323报告均值、样本SD、每seed正确数，AMC23给/40。
文献mean@32、不同底座、fail@128子集和本次统一实测分别标清口径。
