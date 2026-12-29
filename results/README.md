# 如何核对实验结果

[项目首页](../README.md) · [实验报告](../docs/experiment-report.md) · [复现说明](../docs/reproduction.md)

先选要回答的问题。想知道默认方案在全量测试上的效果，查 [Top-50 精排](reranking-top50.json)。想比较同一批商品在不同模型上的效果和耗时，查 [Top-10 汇总](t4-top10/summary.json)。两批实验的查询数、候选深度和阈值不同。

## 标题分类

分类 v2 按组划分。标题分类衡量商品大类能否判断正确。判断是否同款时，另看下方召回与精排实验。

| 文件 | 记录内容 |
| --- | --- |
| [classification-models.md](classification-models.md) | 五种标题分类器的验证集对照 |
| [classification-optuna.md](classification-optuna.md) | 调参记录与不同随机种子的稳定性 |
| [classification-v2-split.json](classification-v2-split.json) | 训练、验证、测试的类目计数及文件指纹 |

## 召回实验

先区分小库探索与正式图库，再区分验证与测试。正式测试看外层测试字段。

| 文件 | 记录内容 |
| --- | --- |
| [retrieval-additional-experiments.md](retrieval-additional-experiments.md) | 文本编码、索引和融合头的补充验证 |
| [retrieval-category-comparison.md](retrieval-category-comparison.md) | 小库预测类目过滤前后的覆盖率 |
| [retrieval-e5-v2.json](retrieval-e5-v2.json) | 多语言文本召回的独立记录 |
| [retrieval-outer.json](retrieval-outer.json) | 正式外层划分、模型选择与召回结果 |

## 索引

比较相同数据上的索引时间。这里只计向量搜索。

| 文件 | 记录内容 |
| --- | --- |
| [milvus-outer-indexes.json](milvus-outer-indexes.json) | 单条与批量检索、候选重合度和建库时间 |

## 精排

固定同一批候选再换打分方法，阈值由对应的验证集选定。

| 文件 | 记录内容 |
| --- | --- |
| [reranking-ablations.json](reranking-ablations.json) | 比较商品对特征、负样本采样和候选深度 |
| [reranking-t4-latency.json](reranking-t4-latency.json) | 两条查询的历史试测。正式速度对照请使用 64 条查询的逐轮记录 |
| [reranking-top50.json](reranking-top50.json) | 3,407 条测试查询的全量指标与各自阈值 |
| [reranking-uncertainty.json](reranking-uncertainty.json) | 按同款组重采样，判断验证差异是否稳定 |
| [reranking-vlm-top10.json](reranking-vlm-top10.json) | 双图模型对照，验证和测试各 64 条查询 |

## 精排计时

两个模型各 64 条查询，候选位置 1–10。各行耗时单位为毫秒。

| 文件 | 记录内容 |
| --- | --- |
| [summary.json](t4-top10/summary.json) | 延迟分布、批量准备、缓存对照和输入指纹 |
| [timings.csv](t4-top10/timings.csv) | 128 行。每行保留 3 次耗时和中位数，共 384 次正式计时 |
| [validation.csv](t4-top10/validation.csv) | 1,280 行。每对商品记录即时重算得分和 3 次缓存打分 |

## 为什么同一个模型有两种阈值

全量对照对每条查询的前 50 条候选选阈值。固定子集只对前 10 条选阈值。即使模型权重相同，两次验证用的查询范围和负例数量也不同。例如同款分类器在页面使用的阈值约为 0.652920，在固定 Top-10 复测中约为 0.664303。精确值分别在 Top-50 测试记录和 Top-10 汇总里。

## 如何对应模型名称

读文档时，**同款分类器**指用商品标题和主图特征逐对打分的轻量模型。原始结果保留以下字段，便于与训练和复核脚本逐项对照。

| 记录位置 | 字段或值 | 含义 |
| --- | --- | --- |
| 全量精排、双图对照 | `siglip2-pair` | 标题和主图都用 SigLIP 2 编码的同款分类器 |
| 精排消融 | `diff` | 绝对差和逐元素乘积组成的对称比较特征，配合轻量分类头 |
| T4 明细与汇总 | `diff`、`qwen` | 图文同款分类器、Qwen3-VL-Reranker-2B LoRA |

在仓库根目录运行 `python3 scripts/verify_t4_top10.py`，可从 CSV 复核延迟、排序和判定变化。逐对文件按原始召回顺序索引，不包含原始同款组标签。离线和在线 Group F1 的数据来源见[复算说明](../docs/reproduction.md#4-复核-t4-精排计时)。
