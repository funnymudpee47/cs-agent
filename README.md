# 电商售前客服 Agent · 带公开评测面板

把「检索不准」这一问题拆开：同一份代码、同一个测试集，三种检索配置（dense / hybrid+RRF / hybrid+RRF+rerank）横向对比，并对每条失败 case 做二分归因。

- 在线 Demo：`TODO`
- 评测报告：`TODO`
- 录屏：`TODO`

## 这个项目回答什么

大多数 RAG demo 停在「能跑」。这个项目想问的是：**它什么时候不准，为什么不准确，改了之后到底好了多少。**

同一套测试集（当前 21 条业务 case，扩到 100 条进行中：正向常规 / 多跳推理 / 歧义噪声 / 无答案负样本），跑多次，只改检索档位，其余代码完全不动。

| 配置 | Recall@20 | Recall@5 | MRR | 拒答正确率 | p95 首响 |
| --- | --- | --- | --- | --- | --- |
| BM25（基线） | 1.000 | 1.000 | 0.894 | 未接入 | 未接入 |
| dense（BGE-small-zh-v1.5 / ONNX） | 0.909 | 0.909 | 0.718 | 未接入 | 未接入 |
| hybrid + RRF | 1.000 | 0.909 | 0.862 | 未接入 | 未接入 |
| hybrid + RRF + rerank | 待做 | 待做 | 待做 | 待做 | 待做 |

> 语料只有 44 个 chunk、10 个商品，且题目多带型号名——**这个规模下的绝对数值不可外推**（BM25 的 1.0 是题目太简单，不是检索强）。这张表的意义是同一测试集上的相对差值，等语料扩到几百 chunk、加入跨型号对比题后才会出现有说服力的分化。


## 失败归因

每条 badcase 按二分法定位到一层，而不是笼统说「答错了」：

1. gold chunk 不在 Top20 → **检索层**（切分 / embedding / query 改写）
2. 在 Top20 但不在 Top5 → **排序层**（融合权重 / rerank）
3. 在 Top5 但答案错 → **生成层**（prompt / 上下文顺序 / 模型）

## 架构

```mermaid
flowchart LR
  A[商品页 20-30 SKU] --> B[结构化 JSON]
  B --> C[切分 + 表格专项]
  C --> D[chunks]
  C --> E[articles]
  D --> F[(pgvector)]
  E --> F
  F --> G{dense / hybrid / +rerank}
  G --> H[意图识别 + 路由]
  H --> I[RAG 回答 / 工具调用]
  I --> J[输出校验]
  K[cases.jsonl] --> L[Runner]
  G --> L
  L --> M[指标 + 归因 + 报告]
```

## 快速开始

```bash
pip install -r requirements.txt
python -m src.ingest.build        # 构建知识库
python -m src.eval.runner --mode dense
python -m src.api.main            # 启动服务
```

## 目录

```
data/raw/skus/     商品结构化数据
data/eval/         测试集（提交进仓库，是核心资产）
src/ingest/        采集、切分、入库
src/retrieval/     三档检索 + 融合 + 精排
src/agent/         意图识别、路由、工具、护栏
src/eval/          runner、指标、归因、报告
src/api/           FastAPI 服务
web/               对话页 + 评测面板
results/           每次评测的结果快照（含 git commit + 数据版本）
```

## 数据来源

全部来自公开商品页，不含任何公司内部数据、客户聊天记录或业务隐私。若你复用这份测试集，请注明来源。

## License

MIT