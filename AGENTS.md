# SPEC：Always-Listening Kimi（Mic 常开 + VAD 分句 + SenseVoice-small 转写 + Kimi 触发 + 悬浮金句窗口）

> 面向：`gemini-cli` / `codex` 这类代码代理可直接落地实现的工程规格文档（SPEC）。
> 关键词：麦克风常开、VAD 分段、SenseVoice-small、转写追加 Markdown、文件写入触发 Kimi（需 pty=true）、置顶小悬浮窗口显示“金句/点子/关键词”、点击打开网页看完整内容并可继续搜索。

---

## 0. 背景与目标

用户希望做一个“一直在听”的本地助手：

* **麦克风常开**
* 通过 **VAD（Voice Activity Detection）** 判断是否在说话，并将语音切分成一句一句（speech segment / utterance）
* VAD 过程中 **不做 ASR，不回显**（降低计算量与干扰）
* 当 VAD 判断一句话结束后，调用 **SenseVoice-small** 做离线/本地 ASR，得到文本
* 将文本以 **带时间戳** 的形式 **append 到一个 Markdown 文件结尾**
* **当 Markdown 文件有写入时**，触发调用 **Kimi**：对最新文本进行“相关信息搜索或回应”
* Kimi 的结果回显在 **总在最上层的小悬浮窗口**：

  * 类似中文输入法候选框那样大（小、无边框、置顶）
  * 只展示一个**简单摘要**（金句/关键词/点子）
  * 可做**跑马灯**（marquee）循环显示，直到被下一条替换
* 若要看完整内容：点击悬浮窗打开一个**网页**（本地 Web UI）

  * 页面展示完整回答、引用/来源（若有）、可复制
  * 提供“搜索链接”进一步 explore（例如把关键词带到搜索引擎 / Kimi 再问一轮）

---

## 1. 范围（Scope）

### 1.1 必做（MVP 必须具备）

1. **音频采集**：默认系统麦克风输入，常开运行。
2. **VAD 分段**：检测语音起止，形成 utterance 音频片段。
3. **ASR**：utterance 结束后调用 SenseVoice-small 输出文本（中文优先，允许中英混）。
4. **日志落盘**：每条转写 append 到 `transcript.md` 文件末尾（带本地时间戳）。
5. **文件写入触发**：监听 `transcript.md` 变化，触发 Kimi 请求（需 `pty=true`）。
6. **悬浮窗口**：

   * 置顶、无边框、小尺寸（类似 IME 候选框）
   * 展示一条“金句/摘要”
   * 支持点击打开本地网页（localhost）
7. **Web 页面**：

   * 展示最近 N 条 Kimi 输出（完整文本）
   * 每条输出含：触发的转写、时间、摘要、完整回答、搜索入口链接

### 1.2 选做（非 MVP，但建议预留接口）

* 多语言自动识别 / 强制语言配置
* 关键词抽取与多条金句轮播
* 热词/唤醒词（例如只有听到“帮我查一下”才触发 Kimi）
* 按窗口聚焦应用（只在某些 App 前台时启用）
* 语音命令（暂停、继续、清空）
* Kimi 工具调用（搜索、引用链接等）更深度集成

### 1.3 不做（明确不在本期）

* 实时逐字回显（明确要求 VAD 过程中不回显）
* 音频上云（默认全部本地处理音频，只上传文本给 Kimi）
* 复杂桌面端 UI 皮肤系统

---

## 2. 术语定义

* **VAD**：语音活动检测。输出“当前是否在说话”的布尔流或概率流，并结合阈值/滞后形成段落。
* **Utterance**：VAD 切分后的一句话音频片段（含起止时间与 PCM 数据）。
* **ASR**：自动语音识别。此处为 SenseVoice-small。
* **Kimi**：用于信息搜索/回应的 LLM（通过 CLI 或 API）。本 SPEC 假设使用 CLI 且 **必须 pty=true**。
* **金句**：悬浮窗展示的单条短摘要（可理解为 punchline / idea / keywords）。

---

## 3. 总体架构

### 3.1 组件划分

1. **Audio Worker（音频与 VAD/ASR）**

   * 常开采集麦克风
   * VAD 分段
   * utterance 结束后将音频送 ASR
   * 输出转写文本，并 append 到 `transcript.md`

2. **File Watcher（文件监听与触发）**

   * 监听 `transcript.md` 末尾追加
   * 解析新增的转写块
   * 做 debounce/coalesce（避免短时间频繁触发）
   * 触发 Kimi 请求，生成结构化结果（摘要 + 完整内容 + 搜索关键词）

3. **Kimi Runner（pty=true）**

   * 以 pseudo-terminal 方式启动/调用 kimi
   * 支持流式输出（可选）
   * 产出最终 answer（markdown 或纯文本）
   * 失败重试与超时控制

4. **Overlay UI（悬浮窗）**

   * 永远置顶
   * 展示最新摘要（金句）
   * 点击打开 Web UI
   * 可选：跑马灯滚动显示摘要文字

5. **Web UI（本地网页）**

   * 展示历史记录与完整内容
   * 每条记录可复制、可再次搜索、可二次追问

6. **Storage（存储）**

   * `transcript.md`：只追加、不覆盖
   * `events.jsonl`：结构化事件日志（每条转写、每次 Kimi 响应）
   * （可选）`responses/`：按时间戳落地的 markdown/JSON 文件

### 3.2 数据流（时序）

1. Mic PCM stream → VAD → utterance buffer
2. utterance end → SenseVoice-small ASR → text
3. text append → `transcript.md`
4. File watcher detect append → build Kimi prompt → Kimi runner（pty=true）
5. Kimi output → summary extraction → write `events.jsonl` / responses
6. Overlay 更新摘要；Web UI 更新列表

---

## 4. 关键行为与业务规则

### 4.1 VAD 切分规则（建议默认值，可配置）

* `speech_start_threshold`: 触发“开始说话”的阈值（概率或能量）
* `speech_end_silence_ms`: 连续静音达到该值判定“结束”
* `min_utterance_ms`: 小于该时长的片段丢弃（过滤噪声/误触发）
* `max_utterance_ms`: 超过该时长强制切段（避免超长）
* **VAD 过程中不回显**：不得进行 partial ASR，也不更新 UI 文本（仅内部 buffer）

### 4.2 ASR 调用策略

* 仅在 utterance end 时调用 SenseVoice-small
* 支持队列：若上一句 ASR 尚未完成，新 utterance 进入队列等待
* ASR 超时后：

  * 记录失败事件
  * 可丢弃该 utterance 或降级（例如保存音频供调试）

### 4.3 `transcript.md` 格式（必须）

* 文件编码：UTF-8
* 只追加（append-only）
* 每条转写以固定块结构写入，便于 watcher 稳健解析：

```md
## [2026-03-03 14:25:19] 🎙️ Utterance
- source: mic
- lang: auto
- duration_ms: 3240
- vad: {start_ms: 120, end_ms: 3360}

文本内容……（单行或多行）
```

约束：

* 时间戳为本地时间（America/Los_Angeles）
* “文本内容”允许多行，但块与块之间至少空一行
* watcher 以 `## [` 作为块起始标记

### 4.4 触发 Kimi 的策略（必须）

* 每次新增转写块都会触发一次 Kimi（MVP）
* 必须做 **debounce**：例如 800ms 内多次写入合并为一次（防止同一句被拆写多次）
* Kimi 输入上下文建议包含：

  * 最新 utterance 文本
  * 最近 N 条转写（例如最近 10 条）作为上下文窗口（可配置）
  * 系统指令：输出摘要 + 完整回答 + 关键词 + 建议搜索 query

### 4.5 Kimi 输出结构（必须）

Kimi 最终输出需要被解析为以下结构（JSON 形态），用于 UI 展示：

```json
{
  "id": "20260303-142519-001",
  "time": "2026-03-03T14:25:22-08:00",
  "trigger": {
    "utterance_time": "2026-03-03T14:25:19-08:00",
    "text": "用户说的话……"
  },
  "summary": "一句金句/点子（<= 30 字优先）",
  "keywords": ["关键词1", "关键词2"],
  "full_markdown": "完整回答（Markdown）",
  "search_links": [
    { "label": "Google", "url": "https://www.google.com/search?q=..." },
    { "label": "Kimi follow-up", "url": "http://localhost:PORT/?q=..." }
  ],
  "meta": {
    "model": "kimi",
    "latency_ms": 820,
    "status": "ok"
  }
}
```

解析要求：

* `summary`：必须存在；若 Kimi 未给出，系统从 full_markdown 自动抽取前 1 句做兜底
* `keywords`：可为空数组
* `search_links`：至少包含一个通用搜索链接

---

## 5. CLI / 运行方式（工程入口）

### 5.1 进程模型（推荐）

* `listener`：音频采集 + VAD + ASR + 写 transcript
* `watcher`：监听 transcript + 调 Kimi + 写 events + 推送 UI
* `ui`：overlay + web server（可合并或拆分）

MVP 可合并成一个进程，但需要模块化便于后续拆分。

### 5.2 配置文件

采用 `config.yaml`（或 `config.json`）：

```yaml
audio:
  sample_rate: 16000
  channels: 1
  device: default

vad:
  backend: silero  # or webrtc
  speech_start_threshold: 0.6
  speech_end_silence_ms: 650
  min_utterance_ms: 400
  max_utterance_ms: 20000

asr:
  engine: sensevoice-small
  model_path: ./models/sensevoice-small
  device: cpu  # or cuda
  batch_size: 1
  timeout_ms: 15000

storage:
  transcript_path: ./data/transcript.md
  events_path: ./data/events.jsonl

kimi:
  mode: cli
  command: kimi
  pty: true
  timeout_ms: 20000
  prompt_template_path: ./prompts/kimi.md
  context_last_n_utterances: 10
  debounce_ms: 800

ui:
  web_port: 17890
  overlay:
    always_on_top: true
    width_px: 520
    height_px: 90
    marquee: true
```

### 5.3 启动命令（示例）

* `npm run dev` / `python -m app` 等均可，但必须在 SPEC 里规定清楚：

**必须提供：**

* `run`：启动全套
* `run --no-ui`：只跑后台（写文件 + Kimi），不弹窗
* `run --no-kimi`：只转写落盘，方便调试

---

## 6. Kimi 调用与 pty=true 约束

### 6.1 约束说明（必须实现）

* 调用 Kimi CLI 时，必须在 pseudo-terminal 环境运行（`pty=true`），否则可能出现：

  * 无法正常流式输出
  * 输出格式异常
  * CLI 交互失败

### 6.2 实现要求（满足其一即可）

* **Node.js**：使用 `node-pty` 启动 `kmi` 进程并读取输出
* **Python**：使用 `pty` / `pexpect` / `asyncio.create_subprocess_exec` + pty 封装
* 需要能捕获：

  * stdout（流式）
  * exit code
  * 超时 kill（优雅终止）

### 6.3 Kimi Prompt 模板（必须提供可编辑文件）

`./prompts/kimi.md` 示例（MVP 版本）：

````md
你是一个“随身信息检索与点子助手”。

你会收到用户刚刚说的一句话，以及最近的上下文转写。请完成：
1) 给出一句“金句/点子/关键词总结”（尽量短，<=30字）
2) 给出完整回答（可分点，尽量可执行）
3) 给出3~7个关键词
4) 给出1~3条可用于进一步搜索的query（中文或中英混合均可）

输出严格使用以下格式（便于机器解析）：

SUMMARY: ...
KEYWORDS: kw1, kw2, kw3
QUERIES:
- ...
- ...
ANSWER:
```markdown
...完整回答...
````

上下文如下： <CONTEXT>
{{recent_transcripts}} </CONTEXT>

最新一句： <UTTERANCE>
{{last_utterance}} </UTTERANCE>

````

解析器必须能从上述格式稳定提取字段。

---

## 7. 悬浮窗口（Overlay）规格

### 7.1 外观与交互（必须）

- 窗口：
  - 无标题栏（frameless）
  - 透明或纯色背景均可（MVP 允许简单实现）
  - `always_on_top = true`
  - 固定大小（默认 520×90，可配置）
  - 显示在屏幕顶部或右上角（可配置）
- 内容：
  - 单行或两行文本：显示 `summary`
  - 若开启 marquee：当 summary 超过一行时滚动展示
- 交互：
  - 单击窗口：打开 Web UI（`http://localhost:{port}`）
  - 右键菜单（可选）：暂停/继续、打开日志目录、退出

### 7.2 更新规则（必须）

- 每次 Kimi 得到新结果，Overlay **立即替换**为最新 summary
- 若 Kimi 失败：
  - Overlay 显示短错误提示（例如 “Kimi: timeout”）
  - 不影响后续继续监听

---

## 8. Web UI 规格

### 8.1 页面（必须）

- 首页 `GET /`：
  - 展示最近 N 条记录（从 `events.jsonl` 读取）
  - 每条记录包含：
    - 时间
    - 触发转写文本
    - summary（金句）
    - full_markdown（渲染或原样显示）
    - 搜索链接（search_links）
- 详情页 `GET /event/{id}`（可选，MVP 可用锚点展开代替）
- 搜索/二次探索：
  - `GET /search?q=...`：跳到外部搜索引擎
  - `GET /ask?q=...`：把 query 作为新问题再走一次 Kimi（选做）

### 8.2 数据更新（建议）

- MVP：前端轮询 `GET /api/events?since=...`
- 更好：WebSocket/SSE 推送最新事件

---

## 9. 存储与日志

### 9.1 文件清单（必须）

- `./data/transcript.md`：转写追加日志
- `./data/events.jsonl`：结构化事件（JSON Lines，一行一个 JSON）

### 9.2 `events.jsonl` 事件类型

至少两类事件：

1) `asr_transcript`（可选写入，但建议有）
```json
{"type":"asr_transcript","time":"...","utterance_id":"...","text":"...","duration_ms":3240}
````

2. `kimi_response`（必须）
   （见 4.5 的结构）

---

## 10. 错误处理与鲁棒性

### 10.1 断麦/设备不可用

* 检测到音频设备不可用：

  * 自动重试（指数退避）
  * 记录错误事件
  * Overlay 显示 “Mic error”

### 10.2 ASR 失败

* 记录失败原因、utterance 元信息
* 不阻塞后续 utterance（队列继续）

### 10.3 Kimi 失败（超时/非零退出/解析失败）

* 超时：kill 进程，记录 `status=timeout`
* 解析失败：保存原始输出到 `./data/kimi_raw/` 供排查，并用兜底策略生成 summary：

  * summary = 原始输出前 30 字
  * full_markdown = 原始输出（用 code block 包裹）

---

## 11. 安全与隐私

* 音频默认**不出本机**（VAD 与 ASR 本地跑）
* 仅将“文本转写+必要上下文”发送给 Kimi（若 Kimi 为云端）
* 本地 Web UI 只监听 `127.0.0.1`
* 日志文件可能包含敏感信息：

  * 提供 `--data-dir` 参数让用户自定义存放路径
  * （可选）提供 `--redact` 基础脱敏规则（手机号/邮箱）

---

## 12. 性能指标（MVP 验收线）

* VAD 分段延迟：结束后 ≤ 800ms 触发 ASR（取决于 `speech_end_silence_ms`）
* ASR 延迟：普通一句话（<5s）在 CPU 下 ≤ 2.5s（允许依机器浮动；以可用为先）
* Kimi 延迟：≤ 20s 超时兜底
* Overlay 更新：Kimi 完成后 ≤ 200ms 更新显示

---

## 13. 测试计划（可执行的验收用例）

### 13.1 单元测试

* VAD 状态机：连续噪声/短静音/长静音边界
* transcript block 解析器：多行文本、空行、异常格式
* Kimi 输出解析器：严格格式、缺字段、乱序字段

### 13.2 集成测试

1. 对着麦克风说一句短句：

   * `transcript.md` 追加一块
   * 触发 Kimi，`events.jsonl` 增加 `kimi_response`
   * Overlay 显示 summary
2. 快速说两句：

   * debounce 合理（可配置），不出现重复触发或错乱
3. Kimi 超时：

   * Overlay 显示错误摘要
   * Web UI 可看到失败记录与原始输出

---

## 14. 里程碑与任务拆分（给 codex/gemini-cli 的执行清单）

### Milestone A：离线转写落盘（无 UI，无 Kimi）

* [ ] 音频采集
* [ ] VAD 分段（状态机 + 参数）
* [ ] SenseVoice-small 调用封装（输入 PCM/文件 → 输出文本）
* [ ] `transcript.md` append 写入（按 4.3 格式）

**验收**：说话后能稳定在 md 里追加块。

### Milestone B：文件监听 + 触发 Kimi（pty=true）

* [ ] watcher 监听文件末尾追加（增量读取）
* [ ] debounce 合并写入
* [ ] Kimi Runner（pty=true）封装 + 超时
* [ ] Kimi 输出解析 → 结构化 JSON
* [ ] 写入 `events.jsonl`

**验收**：每次新增转写都会产生一条 kimi_response。

### Milestone C：Overlay + Web UI

* [ ] 本地 Web Server（静态页 + API）
* [ ] Web UI 显示 events 列表、详情、搜索链接
* [ ] Overlay 置顶窗体（点击打开 Web UI）
* [ ] Overlay 显示 summary（可选 marquee）

**验收**：能看到悬浮金句，点开网页看完整内容并可搜索。

---

## 15. 实现建议（不强制，但有利于一次做对）

> 代码代理可按偏好选择栈；只要满足 SPEC 行为即可。

### 推荐栈 A（Python 一把梭）

* 音频/VAD/ASR：Python（便于接 SenseVoice-small）
* watcher：Python（watchdog）
* Web UI：FastAPI / Flask
* Overlay：PySide6 / PyQt（置顶无边框最省事）

### 推荐栈 B（Python 后端 + Tauri 前端）

* Python：listener + watcher + web server
* Tauri：overlay（小、快、置顶好做）
* Web UI：同一个前端工程复用页面

### pty=true（关键点）

* 若主控用 Node：`node-pty` 是最直接的
* 若主控用 Python：`pexpect`/`pty` 封装最稳

---

## 16. 交付物清单（最终仓库应包含）

* `README.md`：安装、运行、常见问题（含麦克风权限）
* `config.yaml`：默认配置
* `prompts/kimi.md`：可编辑 prompt
* `data/`（运行时生成，可 gitignore）
* 核心模块：

  * `audio_listener.*`
  * `vad.*`
  * `asr_sensevoice.*`
  * `transcript_writer.*`
  * `file_watcher.*`
  * `kimi_runner_pty.*`
  * `kmi_output_parser.*`
  * `overlay_ui.*`
  * `web_server.*`

---

如果你希望我再把它“更像 codex 工单”的格式（例如：把每个模块要实现的函数签名、输入输出类型、以及目录结构都固定下来），我也可以直接在这个 SPEC 下面追加一份 **模块 API 规格（Interface Spec）**，让代码代理可以更机械地按接口填实现。

