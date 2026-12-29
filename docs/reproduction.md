# 复现说明

所有命令从仓库根目录运行。实验使用 Python 3.12、Linux、Tesla T4 及 CUDA 版 PyTorch 2.9.1。先按本机 NVIDIA 驱动选择可用的 PyTorch CUDA 构建，再安装其余依赖。LoRA 路径还需要能运行 Qwen3-VL 的 LLaMA-Factory 环境。 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) · [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**已有结果可以直接复核。** 如果只想复算 64 条查询的计时和缓存差异，直接跳到[第 4 节](#4-复核-t4-精排计时)，无需模型和 GPU。下文训练与页面启动命令依赖本地数据和权重。

## 1. 本地数据与模型

### 运行前先选目标

| 想运行什么 | 最少需要哪些内容 |
| --- | --- |
| 核验已发布的 T4 数字 | Python 标准库和仓库中的三份记录，见第 4 节 |
| 对一条新商品运行命令行 | 图库清单和主图、冻结向量、召回融合头、图文同款分类器权重及对应编码器 |
| 用网页对比两种召回 | 命令行所需文件、标题分类模型、Gradio 和 Milvus Lite |
| 复现双图 LoRA 实验 | 冻结候选、固定商品对、双图基座和微调环境，见第 2.3 节 |

### 数据目录

| 路径 | 内容 |
| --- | --- |
| `data/raw/train.csv`、`data/raw/train_images/` | 原始 Shopee 刊登与主图 |
| `data/raw/processed/{train,val,test}.jsonl` | 历史实验的外层划分，逐行存同款组，组内刊登带 `title_processed`；完整图库 34,250 条 |
| `data/raw/ft2/{train,val}.csv` | ArcFace 数据版本，内容是逐刊登 JSONL |
| `data/processed/classification_v2/` | 刊登级分类总表及 `classification_metadata.json` |
| `data/processed/classification_split_v2_seed1234/` | 分类 v2 的三份 CSV 和带文件 SHA-256 的 `split_metadata.json` |
| `models/` | 各官方预训练模型的本地目录或链接，目录名与脚本中的模型名一致 |

原始 Shopee 数据可从 Kaggle 获取。历史外层切分、ft2、逐刊登补充标签及复核记录需要自行准备或从有权访问的副本取得。仅有 Kaggle 原始数据时，可创建独立的分组划分和类目标签。脚本会校验基准数据的行数、分割哈希和特征顺序，独立数据版本需显式维护新的口径，指标也需重新测量。仓库中的分类定义与汇总数据可用于核对口径。 [数据来源](https://www.kaggle.com/competitions/shopee-product-matching/data)

Demo 所需预训练模型目录为 `mmBERT-small`（训练用）、`Qwen3-Embedding-0.6B`、`siglip2-so400m-patch14-384`。补充对照另用 `multilingual-e5-large-instruct`、`siglip-so400m-patch14-384` 及 `harrier-oss-v1-270m`。可从各模型的官方模型卡取得权重。 [mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small) · [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) · [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch14-384)

## 2. 分类、召回和精判

### 2.1 可选的标题分类

使用已有权重启动页面时，直接到[第 3 节](#3-同款识别-demo)。如果只做全库命令行检索，可以跳过标题分类。网页的同类对照需要可用的分类权重。

**数据前提。** 标题分类训练还会读取 `data/processed/classification_v2/classification_metadata.json`。仓库提供的[类目口径](../configs/category-taxonomy.json)可用于核对分类名称。从初始标注构建分类数据时，[构建脚本](../scripts/build_classification_dataset.py)还要读取历史试标表、逐组预标和 `configs/classification_v1_decisions.json`，并核对类目版本。这些历史标注需单独准备。已有分类总表时可以直接用[按组划分脚本](../scripts/split_classification_dataset_v2.py)生成训练、验证和测试文件。

构建脚本默认读取 `configs/category_taxonomy_v5.json`，其中还包含类目版本和边界规则。仓库中的类目清单只列出最终定义，无法补齐历史人工复核记录。

**训练顺序。** 调参脚本读取历史基线 `runs/title-classification/v2-seed1234-t4/mmBERT-small/metrics.json`，再用两个随机种子复验。新环境先生成基线，已有相同版本指标时跳过基线训练命令。训练参数与[标题分类对照](../results/classification-models.md)保持一致。基线训练要求目标目录尚未创建。

```bash
mkdir -p runs/title-classification/optuna-mmbert-v2
python scripts/train_title_classifier.py models/mmBERT-small runs/title-classification/v2-seed1234-t4/mmBERT-small --seed 1234
python scripts/tune_mmbert.py runs/title-classification/optuna-mmbert-v2 --trials 8
```

页面默认读取历史实验的 `trial-01/model`。重跑时检查调参输出中的 `selected_checkpoint`，并在启动前核对页面配置中的类目模型目录。替换分类器后，同类检索用的图库类目也要更新。

### 2.2 训练召回和同款分类器

准备外层评估与训练数据后，从原图生成 SHA-256 清单、生成召回缓存，再训练召回与精判。

```bash
python scripts/audit_raw_data.py
python scripts/evaluate_benchmark_baselines.py \
  Qwen3-Embedding-0.6B multilingual-e5-large-instruct siglip2-text \
  siglip2-so400m-patch14-384 siglip-so400m-patch14-384
python scripts/train_benchmark_arcface.py audit
python scripts/train_benchmark_arcface.py fit --text Qwen3-Embedding-0.6B
python scripts/train_benchmark_arcface.py fit --text siglip2-text
python scripts/train_benchmark_arcface.py test
python scripts/run_benchmark_rerank.py mine
python scripts/run_benchmark_rerank.py train
```

完成主流程后，可选择复测索引或对照模型。索引评测需要先安装 Demo 的 Milvus 依赖，精排消融依赖训练样本和冻结候选。使用独立输出目录保存新结果。

```bash
python scripts/benchmark_milvus_recall.py outer --compare-indexes --output runs/retrieval/milvus-outer.json
python scripts/rerank_ablations.py
```

召回融合头学习区分同款组，标题分类器学习区分商品大类。同款分类器在验证集选择阈值。运行 [训练脚本](../scripts/run_benchmark_rerank.py) 后，检查 `runs/rerank/candidates.npz` 中的刊登顺序与数据指纹，再为页面准备 `siglip2-pair.pt`。基准结果按固定候选计算，页面重新检索时结果可能略有变化。

### 2.3 双图模型对照

加载微调权重的打分脚本需要安装与本机 Transformers 兼容的 `peft`。召回和轻量图文分类器可独立训练。页面默认的同款判定直接使用已训练的分类器，无需双图模型权重。

双图 LoRA 对照在挖掘训练对后运行。生成脚本按当前目录写入多模态路径，LoRA CLI 在独立环境运行。对照还需要 Qwen3-VL-2B-Instruct、Qwen3-VL-Reranker-2B 和 Qwen 多模态预处理依赖。

```bash
python scripts/prepare_llamafactory_rerank.py
llamafactory-cli train runs/rerank/llamafactory-sft.yaml
python scripts/score_rerank_comparison.py qwen-instruct-zero
python scripts/score_rerank_comparison.py qwen-instruct-lora
python scripts/score_rerank_comparison.py qwen-vl-reranker-zero
python scripts/prepare_vl_reranker_sft.py
llamafactory-cli train runs/rerank/llamafactory-reranker-sft.yaml
python scripts/score_rerank_comparison.py qwen-vl-reranker-lora --cache-vision
python scripts/score_rerank_comparison.py report
```

## 3. 同款识别 Demo

[**查看完整操作视频**](https://raw.githubusercontent.com/ewboZ/multimodal-product-matching/main/docs/media/gradio-demo.mp4) · MP4，1 分 50 秒，1440 × 900，中文操作字幕 · [按时间查看样例与预期结果](experiment-report.md#gradio-操作实录)


```bash
python -m pip install -r requirements-demo.txt
python scripts/product_matching_demo.py --port 8766
```

启动前检查同一数据版本的模型与特征文件。页面在初始化时加载标题类目模型。即使只用全库模式，也要预先准备这份权重。

| 模型文件 | 路径 |
| --- | --- |
| 分类权重 | `runs/title-classification/optuna-mmbert-v2/trial-01/model/` |
| 冻结编码器的图库向量 | `runs/retrieval/benchmark-pretrained/{Qwen3-Embedding-0.6B,siglip2-text,siglip2-so400m-patch14-384}.npz` |
| ArcFace 融合头 | `runs/retrieval/benchmark-arcface/Qwen3-Embedding-0.6B/best.pt` |
| 轻量图文同款分类器 | `runs/rerank/siglip2-pair.pt` |

首次启动可用缓存向量建索引。Milvus Lite 图库默认位于 `runs/listing-check/catalog.db`。打开 [同款识别 Demo](http://127.0.0.1:8766/)。使用远程 GPU 时，将 `YOUR_SSH_HOST` 换成自己的 SSH 主机别名，在本机运行 `ssh -N -L 8766:127.0.0.1:8766 YOUR_SSH_HOST`。

选择全库、同类或对比模式。全库模式跳过类目预测，对比模式的类目只用于同类路线。界面先展示按召回分数排序的前 8 张候选图，再展示同款精判结果。精判表展示刊登 ID、召回排名、两阶段分数和阈值判定。点选图库样例时会排除原刊登。

精判结束后，每路结果卡显示「找到疑似同款」或「暂无候选通过阈值」。通过的候选可按型号、规格和包装数量继续核对。展开「随机样例」可从图库无放回抽取 8 条刊登，点击图片载入查询，点「换一批随机样例」重新抽取。

### 双路检索回归检查

在「商品样例」中分别载入下列商品，选择「对比两种召回」。表格记录当前数据版本的验收结果，括号内为通过阈值且与查询同组的数量。

| 样例 | 全库通过数（同组） | 同类通过数（同组） | 检查重点 |
| --- | ---: | ---: | --- |
| Nivea 洁面泡沫 100 mL | 8（2） | 8（2） | 排除查询自身后，两路候选池分别为 34,249 和 6,340 条。核对返回商品的容量和包装。 |
| NERF 玩具发射器 · 两路差异 | 1（1） | 0（0） | 检查同类路线的空结果，以及全库路线能否保留同组商品。 |
| Ma Glow 护肤品 · 易混候选 | 1（0） | 1（0） | 记录两路均接受的异组候选，核对品牌、系列和规格。 |

另外用固定种子抽取了 8 条刊登做双路检索。用空白图片和无关标题做负控时，两路均显示「暂无候选通过阈值」。

## 4. 复核 T4 精排计时

**先判断复算是否成功。** 终端最后一行应显示 55.62 倍。两个模型的精排中位数分别应为 67.09 ms、3,731.13 ms。缓存与即时重算之间，同款分类器的判定变化为 0 对，Qwen 为 1 对。这里重算已有 CSV 中的统计量，耗时来自原始 T4 实验。

在仓库根目录运行以下命令。复算仅需 Python 3.9 或更高版本的标准库，通常几秒内即可完成。

```bash
python3 scripts/verify_t4_top10.py
```

- [timings.csv](../results/t4-top10/timings.csv) 包含两个模型各 64 行，`index` 是固定测试清单的行号（0–63）。`ms1`、`ms2`、`ms3` 记录三次独立调用的耗时，单位为毫秒。先重算每行中位数，再从每模型 64 个中位数计算 Mean、P50、P95、Min、Max。P95 在排序后第 60 和 61 个值之间线性插值，后一个值的权重为 0.85。
- [validation.csv](../results/t4-top10/validation.csv) 有 1,280 行。按 `model`、`index`、`candidate_rank` 唯一定位商品对，其中 `candidate_rank` 表示最初的召回次序（1–10）。`direct_score` 是每条查询重新计算候选特征的得分，`cached_1` 到 `cached_3` 是三次正式请求的得分。脚本检查三次分数是否一致，再对比阈值判定、首位、完整排序和分差。分数相同按召回顺序排列。
- [summary.json](../results/t4-top10/summary.json) 保存统计、候选准备时间、环境和输入指纹。历史字段 `diff` 对应 SigLIP 2 图文同款分类器，`qwen` 对应 Qwen3-VL-Reranker-2B LoRA。`archived_f1` 取自原始离线对照，`online_f1` 来自缓存计时路径，`direct_f1` 来自即时重算。此次发布按位置对齐商品对，省略原始刊登 ID 和标签。复算 Group F1 还需原始同款组及完整图库的同组数量。

仓库内的复核脚本只读取已发布的计时和分数。重新采集 GPU 时间需要另备计时程序，并先按第 2 节准备模型和特征。在 `scoring_subset.json` 中取测试行，用 `candidates.npz` 按查询核对前 10 个候选的 ID 和顺序。同款分类器使用已有图库向量，Qwen 按图片去重保存视觉编码器和 DeepStack 的输出。候选准备结束后，将两路特征分别驻留在 GPU。查询不能命中候选特征缓存。两种模型分别预热、同步、测量并保留三轮记录。详细边界见[精排计时实验](experiment-report.md#t4-推理与候选图缓存)。
