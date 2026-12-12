# 复现说明

所有命令从仓库根目录运行。实验使用 Python 3.12、Linux、Tesla T4 及 CUDA 版 PyTorch 2.9.1。先按本机 NVIDIA 驱动选择可用的 PyTorch CUDA 构建，再安装其余依赖。LoRA 路径还需要能运行 Qwen3-VL 的 LLaMA-Factory 环境。 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) · [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 1. 本地数据与模型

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

现有分类 v2 文件齐备后，Optuna 执行 8 个试验。模型输出用于分类及同类过滤，Demo 的默认分类工件是历史所选的 `trial-01/model`。

```bash
mkdir -p runs/title-classification/optuna-mmbert-v2
python scripts/tune_mmbert.py runs/title-classification/optuna-mmbert-v2 --trials 8
```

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

```bash
python -m pip install -r requirements-demo.txt
python scripts/product_matching_demo.py --port 8766
```

启动前检查同一数据版本的模型与特征文件。

| 工件 | 路径 |
| --- | --- |
| 分类权重 | `runs/title-classification/optuna-mmbert-v2/trial-01/model/` |
| 冻结编码器的图库向量 | `runs/retrieval/benchmark-pretrained/{Qwen3-Embedding-0.6B,siglip2-text,siglip2-so400m-patch14-384}.npz` |
| ArcFace 融合头 | `runs/retrieval/benchmark-arcface/Qwen3-Embedding-0.6B/best.pt` |
| Diff 精判头 | `runs/rerank/siglip2-pair.pt` |

首次启动可用缓存向量建索引。Milvus Lite 图库默认位于 `runs/listing-check/catalog.db`。打开 [同款识别 Demo](http://127.0.0.1:8766/)。使用远程 GPU 时，在本机运行 `ssh -N -L 8766:127.0.0.1:8766 myserver`。

选择全库、同类或对比模式。全库模式跳过类目预测，对比模式的类目只用于同类路线。界面先展示按召回分数排序的前 8 张候选图，再展示同款精判结果。精判表展示刊登 ID、召回排名、两阶段分数和阈值判定。点选图库样例时会排除原刊登。

精判结束后，每路结果卡显示「找到疑似同款」或「暂无候选通过阈值」。通过的候选可按型号、规格和包装数量继续核对。展开「随机样例」可从图库无放回抽取 8 条刊登，点击图片载入查询，点「换一批随机样例」重新抽取。

### 面试演示顺序

1. 选择 **Nivea 洁面泡沫 100 mL**，启用「对比两种召回」。两路候选池为 34,249／6,340，分别有 8 条通过阈值，其中各有 2 条与查询的原标签同组。
2. 切换 **NERF 玩具发射器 · 两路差异**。全库有 1 条原标签同组候选通过，同类召回零通过。用于解释默认全库召回的原因。
3. 切换 **Ma Glow 护肤品 · 易混候选**。两路各有 1 条通过，但按原标签属于其他组。用于说明高分候选仍需核对品牌和规格。

验收另外对 8 条固定种子的随机刊登运行了双路检索。空白图片与无关标题的负控，两路均显示「暂无候选通过阈值」。
