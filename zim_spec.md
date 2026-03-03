# SPEC：Wikipedia ZIM → 生成式检索（DSI/GTR 风格）→ Top-10 DocID（URL 对应词条）→ Python API + HTML Demo

## 0. 背景与目标

你有一个 Wikipedia `.zim` 离线包（ZIM 文件）。希望训练一个 **Generative Retrieval Transformer**（偏 **DSI/GTR 风格**：输入 query，模型“生成”目标文档 ID），并提供一个 **Python + HTML** 的可运行 Demo：

- 输入：`query`（用户搜索文本）
- 输出：`top-10 doc_id`（每个 doc_id 对应 zim 里的词条，等价于 URL/key）
- Demo：本地 Web（Python 后端 + HTML 前端）可交互搜索并展示结果

**本项目必须提供端到端 pipeline**：ZIM 解析 → 数据集构建 → 训练 → 推理（Top-10）→ Web Demo。

---

## 1. 非目标（Non-goals）

- 不追求“全维基规模”的可用性/指标达到论文水平（ZIM 很可能百万级条目，训练成本极高）。
- 不实现复杂的在线爬取/增量更新。
- 不要求支持多语言混合评测、复杂 relevance 标注。

> 但：必须提供 **“可扩展”的设计**（可用子集跑通 Demo，也能通过参数扩到更大规模）。

---

## 2. 总体交付物（Deliverables）

项目根目录包含：

1. **ZIM 解析与导出**
   - `scripts/extract_zim.py`：从 `.zim` 导出条目（url/title/text/html 可选）到 `data/`  
2. **训练数据构建**
   - `scripts/build_pairs.py`：构造 (query, doc_id) 训练对（支持多种 query 生成策略）
3. **DSI/GTR 训练**
   - `train.py`：基于 seq2seq（T5/FLAN-T5 等）训练生成式检索模型
4. **推理与 Top-10 生成**
   - `infer.py`：给定 query → beam search / group beam search → top-10 doc_id
   - 支持 **约束解码**，保证输出 doc_id 格式合法且可解码
5. **Web 服务 + HTML Demo**
   - `app.py`（FastAPI）：`/api/search?q=...` 返回 top-10
   - `static/index.html`：搜索框 + 结果列表（doc_id + title + url）
6. **映射与工件**
   - `artifacts/docstore.jsonl` 或 `parquet`：doc_id ↔ url ↔ title ↔ 预览文本
   - `artifacts/id_map.json`：doc_id(整数) ↔ url(字符串)
   - `artifacts/model/`：训练好的模型与 tokenizer
7. **测试与验收脚本**
   - `tests/test_docid_codec.py`
   - `tests/test_api.py`（可选）
   - `eval.py`：Recall@10 等简单评估

---

## 3. 技术路线（核心设计）

### 3.1 DocID 表示：采用 DSI 风格的 **Base-N 分解编码**（避免“每篇文章一个 token”的爆炸）

直接把 URL 当作生成目标会太长且难学；给每篇文章分配一个整数 `doc_int_id`，再用 base-N token 序列表示它：

- 设定 `BASE = 256`（可配置）
- 为每个“数字位”创建 token：`<id_000>` … `<id_255>`（共 256 个 token）
- 将 `doc_int_id` 表示为固定长度 `L` 的 base-256 序列：
  - `L = ceil(log_BASE(num_docs))`（由数据规模自动计算）
  - 编码结果为：`<id_a0> <id_a1> ... <id_a(L-1)>`（固定 L 个 token）
- 解码：将 token 序列还原为 `doc_int_id`，再查 `id_map.json` 得到 URL/title

**好处**
- vocab 增量固定（256 个 token + 少数特殊 token）
- 可扩展到数百万文档（调大 L 即可）

> 目标输出 doc_id：对外输出可以是 `zim_url`（最符合“等价 URL”），但内部训练使用 `doc_int_id` 的 base 编码；API 返回同时包含 `doc_int_id` 与 `url`。

---

### 3.2 模型：seq2seq Transformer（DSI 核心）

- 推荐默认：`google-t5/t5-small` 或 `t5-base`（可配）
- 输入：query 文本
- 输出：固定长度 L 的 docid tokens（base-256 序列），最后接 `</s>`（EOS）

训练目标：最大化生成正确 docid token 序列的概率（标准 teacher forcing）。

---

### 3.3 Top-10 推理：Beam Search + 约束解码（强制输出合法 DocID）

为了得到 top-10 doc_id：

- 使用 `generate()`：
  - `num_beams >= 20`
  - `num_return_sequences = 10`
  - 可选 `diversity_penalty` + `num_beam_groups`（提升多样性）
- **约束解码（必须实现）**：
  - 在生成的前 L 步：只允许输出 `<id_000>.. <id_255>`
  - 第 L+1 步：只允许输出 EOS（或强制结束）
  - 禁止其它 token，避免输出乱码
- 去重：
  - 生成的 10 条序列 decode 成 `doc_int_id`
  - 去重后若不足 10，可提高 `num_beams` 或 `num_return_sequences` 补齐，再截断到 10

---

## 4. 数据处理：ZIM → DocStore

### 4.1 从 ZIM 抽取字段

从 `.zim` 中抽取至少：

- `zim_url`：条目唯一 key（相当于 URL/path）
- `title`：标题
- `html` 或 `text`：
  - 如果 ZIM 是 HTML 内容：保留 `html`，并额外抽取 `text`（去标签）
  - 训练 query 生成与 UI 展示至少需要 `title` 与一段简要 `text_preview`

### 4.2 命名空间与过滤建议（可配置）

ZIM 里可能包含图片、索引、meta 等，建议默认过滤：

- 仅保留“文章”命名空间（若库支持）
- 过滤 `mimetype` 非 `text/html`（可配置）
- 过滤过短内容（比如纯导航页）
- 可选：处理 redirects（将 redirect 标题作为额外 query）

> 若无法稳定判断命名空间：至少要保证导出的 `docstore` 中 doc_id 唯一且可定位回 ZIM。

### 4.3 输出格式（必须）

`artifacts/docstore.jsonl`（逐行 JSON，便于流式写入）

每行示例：

```json
{
  "doc_int_id": 12345,
  "zim_url": "A/Artificial_intelligence.html",
  "title": "Artificial intelligence",
  "text_preview": "Artificial intelligence (AI) is intelligence demonstrated by machines...",
  "len_chars": 58231
}
````

以及 `artifacts/id_map.json`：

```json
{
  "12345": "A/Artificial_intelligence.html",
  "12346": "A/Machine_learning.html"
}
```

---

## 5. 训练数据构建：Pairs（query → doc_id）

### 5.1 训练对格式（必须）

`data/pairs_train.jsonl`, `data/pairs_val.jsonl`, `data/pairs_test.jsonl`

每行：

```json
{
  "query": "what is artificial intelligence",
  "doc_int_id": 12345,
  "docid_tokens": ["<id_057>", "<id_048>", "<id_000>"]
}
```

> `docid_tokens` 可在训练时动态生成，但为了可复现与调试，建议落盘。

### 5.2 Query 生成策略（必须提供可切换参数）

至少提供以下策略（可通过 `--query_mode` 选择）：

1. `title_only`（MVP）

   * query = title
   * query = title 小写
   * query = 去掉括号消歧（如 `Mercury (planet)` → `Mercury`）+ 小写
2. `title_plus_first_sentence`（推荐默认）

   * 从 `text_preview` 中抽取第一句或前 200 字作为额外 query
3. `redirects_as_queries`（可选，若 ZIM 可获得 redirect 信息）

### 5.3 数据划分（必须）

* 使用 `hash(zim_url) % 100` 固定划分（保证可复现）：

  * `< 90` train
  * `90-94` val
  * `>= 95` test

---

## 6. 训练实现细节（必须）

### 6.1 Tokenizer 扩展

* 基于 T5 tokenizer
* 添加特殊 token：

  * `<id_000>.. <id_255>`（BASE=256）
* 确保这些 token 不会被拆分（必须作为“独立 token”进入 vocab）

### 6.2 模型训练

* 框架：HuggingFace Transformers + Datasets + Accelerate（或 Trainer）
* loss：标准 seq2seq cross-entropy
* max_input_length：默认 64 或 128（可配）
* max_target_length：固定 `L + 1`（含 EOS）

### 6.3 训练可运行模式（必须）

提供两种模式：

1. `--demo`：

   * 从 docstore 中抽样 `N=5000~50000`（可配）快速训练
   * epoch 1-3
2. `--full`：

   * 使用全部导出 docs（注意资源消耗）

---

## 7. 推理实现细节（必须）

### 7.1 docid 编码器（必须）

实现模块 `zim_gtr/docid_codec.py`：

* `compute_L(num_docs, base) -> L`
* `encode_docid(doc_int_id, base, L) -> list[int_digit]`
* `decode_docid(digits, base) -> doc_int_id`
* `digits_to_tokens(digits) -> list[str]` 与反向

并提供 `pytest` 覆盖：

* 1000 次随机 docid round-trip 编解码一致
* 边界：0、num_docs-1、超过范围报错

### 7.2 约束解码（必须）

实现 `zim_gtr/constrained_decoding.py`：

* 自定义 `LogitsProcessor` 或 `PrefixConstrainedLogitsProcessor`：

  * step < L：mask 只允许 id tokens
  * step == L：mask 只允许 EOS
* 生成参数默认：

  * `num_beams=30`
  * `num_return_sequences=10`
  * 可选 `num_beam_groups=10`, `diversity_penalty=0.3`

### 7.3 结果结构（API 返回）

返回 JSON：

```json
{
  "query": "deep learning",
  "results": [
    {
      "rank": 1,
      "doc_int_id": 12346,
      "zim_url": "A/Deep_learning.html",
      "title": "Deep learning",
      "score": -1.23
    }
  ]
}
```

`score` 可以用 beam 的 sequence logprob（可选但推荐）。

---

## 8. Web Demo（Python + HTML）

### 8.1 后端（FastAPI）

文件：`app.py`

必须提供：

* `GET /api/search?q=...`

  * 返回 top-10 JSON（如上）
* `GET /`：

  * 返回 `static/index.html`
* `GET /static/...`：

  * 静态资源（js/css）

可选增强（推荐）：

* `GET /api/doc?doc_int_id=...`

  * 返回该 doc 的 `title/zim_url/text_preview`
* `GET /article/<doc_int_id>`

  * 直接从 ZIM 读取 HTML 并返回（用于预览打开）

> 仅做本地 demo，不考虑公网安全加固；但要避免明显的路径穿越。

### 8.2 前端（纯 HTML + 原生 JS）

文件：`static/index.html`

UI 要求：

* 输入框（query）
* Search 按钮（或回车）
* 结果列表（10 条）：

  * rank
  * title
  * zim_url（或 doc_id）
  * doc_int_id
  * （可选）点击打开 `/article/<doc_int_id>` 预览

---

## 9. 工程结构（必须）

推荐目录结构：

```
.
├─ README.md
├─ requirements.txt
├─ scripts/
│  ├─ extract_zim.py
│  └─ build_pairs.py
├─ zim_gtr/
│  ├─ __init__.py
│  ├─ zim_reader.py
│  ├─ docid_codec.py
│  ├─ data.py
│  ├─ model.py
│  ├─ constrained_decoding.py
│  └─ utils.py
├─ train.py
├─ infer.py
├─ eval.py
├─ app.py
├─ static/
│  └─ index.html
├─ artifacts/
│  ├─ docstore.jsonl
│  ├─ id_map.json
│  └─ model/
└─ tests/
   ├─ test_docid_codec.py
   └─ test_smoke_infer.py
```

---

## 10. 依赖（必须）

`requirements.txt` 至少包括：

* `transformers`
* `datasets`
* `accelerate`
* `torch`
* `fastapi`
* `uvicorn`
* `pydantic`
* `tqdm`
* `orjson`（可选）
* HTML 解析（用于 text_preview）：

  * `beautifulsoup4`（推荐）

ZIM 读取库（二选一，实际实现可做 fallback）：

* 优先：`libzim` 的 Python binding（若可用）
* fallback：`zimply` 或 `pyzim`

> 实现时：`zim_gtr/zim_reader.py` 里封装统一接口，屏蔽具体库差异。

---

## 11. 命令行使用（必须在 README 写清楚）

### 11.1 导出 docstore

```bash
python scripts/extract_zim.py \
  --zim /path/to/wikipedia.zim \
  --out artifacts/docstore.jsonl \
  --id-map artifacts/id_map.json \
  --max-docs 50000 \
  --text-preview-chars 400
```

### 11.2 构建训练对

```bash
python scripts/build_pairs.py \
  --docstore artifacts/docstore.jsonl \
  --out-dir data \
  --base 256 \
  --query-mode title_plus_first_sentence
```

### 11.3 训练

```bash
python train.py \
  --train data/pairs_train.jsonl \
  --val data/pairs_val.jsonl \
  --model google-t5/t5-small \
  --out artifacts/model \
  --epochs 2 \
  --batch-size 32
```

### 11.4 推理（CLI）

```bash
python infer.py \
  --model artifacts/model \
  --id-map artifacts/id_map.json \
  --query "deep learning" \
  --topk 10
```

### 11.5 启动 Web Demo

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000/
```

---

## 12. 评估（必须提供最小 eval）

`eval.py`：

* 输入：`pairs_test.jsonl`
* 输出：Recall@1 / @5 / @10（对每个 query，模型生成 top-k docid，与真实 docid 是否命中）

---

## 13. 验收标准（Acceptance Criteria）

必须满足：

1. **端到端可跑通**

   * 从 ZIM 导出 docstore
   * 构建 pairs
   * 训练产出 `artifacts/model`
   * CLI 推理返回 10 条 doc
2. **Top-10 合法性**

   * 返回的每个 `doc_int_id` 必须在 `[0, num_docs)` 范围内
   * 能映射到 `zim_url`（`id_map.json` 中存在）
3. **约束解码生效**

   * 输出 token 序列严格为 L 个 `<id_*>` + EOS
4. **Web Demo 可用**

   * 打开首页
   * 输入 query 并展示 top-10（含 title/url）
5. **测试通过**

   * `pytest -q` 至少通过 docid 编解码测试与一个 smoke infer 测试

---

## 14. 实现提示（给 codex/gemini-cli 的执行要点）

* 先实现 `docid_codec.py` 与测试（最关键的基础设施）。
* 再实现 `zim_reader.py`：

  * 统一暴露 `iter_articles()` → yield `{zim_url,title,html/text}`
  * 保证可流式迭代，避免一次性加载到内存
* `extract_zim.py` 只负责写 docstore 与 id_map
* `build_pairs.py` 负责 query 生成与 docid token 落盘
* 训练脚本要把 `BASE/L` 写入 `artifacts/model/config.json`（推理时读取）
* 推理脚本必须实现约束解码，避免生成非 docid token
* Web 服务启动时加载：

  * 模型（一次）
  * id_map 与 docstore（可选：docstore 建立 dict 用于 title 查询；否则只展示 url）

---

## 15. 可选增强（Stretch）

* 使用 `group_beam_search` + diversity penalty 提升 top-10 多样性
* 缓存最近 query 的结果（LRU）
* `/article/<doc_int_id>` 支持直接渲染该条目的 HTML（从 ZIM 读取）
* 增加 `--negative-sampling` 做更强训练（不强制）

---

