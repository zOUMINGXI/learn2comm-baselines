# LEARN2COMM baseline handoff

用于协作者复现Absolute Zero、R-Zero、文本Agent0、SOAR，并按LEARN2COMM统一协议评测。
2026-12-01只读核对正式Qwen3-8B实验。包含固定上游版本、比较配置、推理评分与共享H200资源规划。
训练待办见 [TRAINING](docs/TRAINING.md)，比较口径见 [FAIRNESS](docs/FAIRNESS.md)。

## 在执行人的Linux GPU机器上开始

    git clone https://github.com/zOUMINGXI/learn2comm-baselines.git
    cd learn2comm-baselines
    python3 -m venv .venv-eval
    source .venv-eval/bin/activate
    pip install -r requirements-eval.txt
    hf download Qwen/Qwen3-8B-Base --revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 --local-dir models/Qwen3-8B-Base
    python evaluation/generate.py --prepare-only --model-base models/Qwen3-8B-Base --label rawbase
    python scripts/resources.py --mode eval
    python scripts/evaluate.py --model-base models/Qwen3-8B-Base --label rawbase --output-dir runs/rawbase --smoke-only
    python scripts/evaluate.py --model-base models/Qwen3-8B-Base --label rawbase --output-dir runs/rawbase_full

推理依赖来自实际8B环境及已用评分器。环境安装、模型下载由执行人在其机器完成。
smoke-only用4条合成请求，不给benchmark分。正式评分执行生成的Python程序，使用隔离CPU环境。
PEFT checkpoint增加 --adapter /path/to/final --seed 190321，其他协议相同。
合并模型用 --model-base /path/to/merged，保留官方Base tokenizer/config。
--wait-seconds 30等待显存；自动选当前最空的1卡，至少32GiB空闲，预留6GiB，BF16低并发4/高并发32。
数字CUDA_VISIBLE_DEVICES限制会被遵守，UUID/调度器重映射需走调度器及直接generate.py入口。
规划快照无法保证新任务进入后的显存，不改greedy/4096/8192上下文。

## baseline适配

    python scripts/prepare_upstream.py absolute_zero
    python scripts/prepare_upstream.py r_zero
    python scripts/prepare_upstream.py agent0
    python scripts/resources.py --mode train

各官方项目独立环境和训练入口，落实TRAINING中的8B/LoRA改动。SOAR为论文复现任务。
完整累计预算待原始成本归属汇总，当前不宣称严格匹配。
旧9B烟测和文献成绩不填入8B统一实测表。

## 交接结果
每seed提交checkpoint位置、配置、环境、patch、成本与四项结果。模型与大日志存执行人的远端。
固定评测数据和出处见 [data/README](data/README.md)，测试题仅供最后评分。
本仓库不会绑定原实验机器，也没有启动原GPU队列。

## LEARN2COMM 自有方法核心代码

首批可独立运行的 CPU 核心接口已放在 [method/](method/README.zh-CN.md)：接收者条件化教学、程序提取、批次长期反馈到消息偏好、交叉配对分析。
包含英文说明、合成示例与 6 项 CPU 测试。完整 GPU 训练、课程生成与调度链尚未在此发布；具体范围见 [method/README.md](method/README.md)。
