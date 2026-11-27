# 设备手册知识库问答系统

> 把一屋子 PDF 产品说明书，变成一个"问一句、答一段、还能配图"的问答机器人。

基于 **LangGraph + FastAPI + Milvus + BGE-M3 + 千问** 搭建的企业级 RAG（检索增强生成）知识库系统。
面向的真实场景是：**IT 设备 / 工业产品的手册问答**——用户在聊天框里问"HAK180 烫金机开机要设多少度"，
系统从几十份手册里找到那一段原文，附上手册里的示意图，再用大模型组织成一段人话。

项目内置 `doc/` 目录下 85 份真实设备手册（华为擎云系列、联想/至像打印机、H3C 路由器、万用表等）作为示例语料。

---

## 目录

- [它能做什么](#它能做什么)
- [核心特性](#核心特性)
- [系统架构](#系统架构)
- [快速开始](#快速开始)
- [配置说明（.env）](#配置说明env)
- [目录结构](#目录结构)
- [核心流程](#核心流程)
- [存储设计](#存储设计)
- [HTTP 接口](#http-接口)
- [关键参数调优](#关键参数调优)
- [常见问题排查](#常见问题排查)
- [已知限制与 Roadmap](#已知限制与-roadmap)
- [安全提醒](#安全提醒)

---

## 它能做什么

**用户视角：**

1. 打开 `chat.html`，输入"HAK180 烫金机有什么安全警告？"
2. 页面顶部实时显示"正在：确认问题产品 → 切片搜索 → 重排序 → 生成答案"
3. 答案逐字流式吐出，引用手册原文，末尾自动附上手册里的两张警示图

**管理员视角：**

1. 打开 `import.html`，拖入一份新的 PDF 手册
2. 后台自动跑完"解析 → 切分 → 商品名识别 → 向量化 → 入库"
3. 前端实时显示 7 个节点的进度，处理完就能在聊天页提问

**它不做的事：**不做多租户、不做权限、不做在线编辑知识库、不做增量更新（同一手册重复导入会整份覆盖）。

---

## 核心特性

- **两条独立流水线**：离线导入与在线问答各是一个 LangGraph 状态图，互不阻塞，可分别部署。
- **商品名做检索路由**：导入时给每个切片打上 `item_name`，问答时先确认"你在问哪个产品"，再用 `item_name in [...]` 把检索范围锁死，**从机制上避免跨产品串答案**——这是本项目最核心的设计。
- **四路召回 + RRF 融合**：向量检索、HyDE 假设文档检索、MCP 联网搜索、知识图谱检索（待接入）并行执行，再按倒数排名融合。
- **真·混合检索**：BGE-M3 一次编码同时产出稠密（1024 维）+ 稀疏向量，Milvus 端 `WeightedRanker` 加权融合，语义与型号关键词兼顾。
- **动态 TopK**：重排后不硬取前 N 条，而是检测分数"断崖"提前截断，避免把噪声喂给大模型。
- **多模态图片链路**：MinerU 抽图 → Qwen-VL 生成 50 字图注 → 存 MinIO → 答案按 `【图片】` 协议单独成块渲染。
- **SSE 流式输出**：`ready / progress / delta / final / error` 五类事件，进度条与打字机效果并行。
- **全链路降级兜底**：LLM 挂了用文件名兜底、重排挂了回落原序、上传失败换 Content-Type 重试、MinIO 失败只告警不中断。
- **幂等入库**：按 `item_name` 先删后插，重复导入不产生脏数据。

---

## 系统架构

```
┌─────────────────────────── 离线导入（:8000）───────────────────────────┐
│                                                                        │
│  上传 PDF/MD                                                           │
│      │                                                                 │
│      ▼                                                                 │
│  node_entry ──► node_pdf_to_md ──► node_md_img ──► node_document_split │
│  (判类型)        (MinerU 云端)      (Qwen-VL 图注)   (标题切分+长切短合)│
│                                                          │             │
│                                                          ▼             │
│                              node_item_name_recognition ──► node_bge_embedding
│                              (LLM 识别商品名)                (BGE-M3 双向量)
│                                                          │             │
│                                                          ▼             │
│                                                  node_import_milvus    │
│                                                  (建表+幂等写入)         │
└────────────────────────────────────────────────────────────┼───────────┘
                                                             │
        ┌────────────────┬───────────────┬───────────────────┘
        ▼                ▼               ▼
   Milvus           MinIO           MongoDB
 kb_chunks       原始文件/图片      chat_message
 kb_item_names                     （会话记忆）
        │
        └───────────────────┐
                            ▼
┌───────────────────────── 在线问答（:8001）─────────────────────────────┐
│                                                                        │
│  提问 ──► node_item_name_confirm（意图网关）                            │
│             │                                                          │
│             ├─ 命中唯一/反问/拒答 ─────────────────────┐                │
│             │                                          │                │
│             └─ 进入检索 ──► node_multi_search（分叉）   │                │
│                              ├──► node_search_embedding        │        │
│                              ├──► node_search_embedding_hyde   │        │
│                              ├──► node_web_search_mcp          │        │
│                              └──► node_query_kg（待实现）       │        │
│                                        │                       │        │
│                                        ▼                       │        │
│                            node_join ──► node_rrf ──► node_rerank       │
│                                        │                               │
│                                        ▼                               │
│                            node_answer_output ──► SSE / JSON           │
│                                        ▲                               │
│                                        └───────────────────────────────┘
└────────────────────────────────────────────────────────────────────────┘
```

技术栈一览：

| 层 | 选型 |
|---|---|
| Web 服务 | FastAPI + Uvicorn |
| 流程编排 | LangGraph（StateGraph / 条件边 / 并行分支） |
| 大模型 | 阿里云百炼 OpenAI 兼容接口（`qwen-flash` 文本、`qwen3-vl-flash` 视觉） |
| 向量模型 | BAAI/bge-m3（稠密 1024 维 + 稀疏） |
| 重排模型 | BAAI/bge-reranker-large |
| 向量库 | Milvus 2.x |
| 文档解析 | MinerU 云端 API（`vlm` 模式） |
| 对象存储 | MinIO |
| 会话记忆 | MongoDB |
| 知识图谱 | Neo4j（已配置，检索节点待实现） |
| 前端 | 原生 HTML + EventSource（无构建步骤） |

---

## 快速开始

### 1. 环境要求

- **Python ≥ 3.11**（`pyproject.toml` 强制要求）
- 推荐 Windows 10/11 或 Linux，内存 ≥ 16 GB
- 磁盘 ≥ 15 GB（模型权重 + 手册语料 + 解析中间产物）
- **可选**：NVIDIA GPU（装了会快很多，纯 CPU 也能跑，只是首次加载 BGE-M3 要等 1~2 分钟）

### 2. 依赖的外部服务

| 服务 | 用途 | 必需 | 备注 |
|---|---|---|---|
| Milvus | 向量库 | ✅ | 默认连 `http://47.94.86.115:19530`，建议换成本地或自己的实例 |
| MinIO | 存原文件与图片 | ✅ | 需开启匿名只读（代码会自动给桶设 `s3:GetObject` 策略） |
| MongoDB | 会话历史 | ✅ | 集合 `chat_message` 会自动建索引 |
| MinerU 云端 API | PDF → Markdown | ✅ | 需在 [mineru.net](https://mineru.net) 申请 Token |
| 阿里云百炼 | LLM / VL / MCP | ✅ | 一个 `OPENAI_API_KEY` 全搞定 |
| Neo4j | 知识图谱 | ❌ | 目前代码未真正调用 |

### 3. 安装依赖

项目用 [uv](https://github.com/astral-sh/uv) 管理依赖（仓库内有 `uv.lock`）：

```bash
# 安装 uv（如已安装可跳过）
pip install uv

# 同步依赖（自动创建 .venv）
uv sync
```

不用 uv 也可以：

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -e .
```

### 4. 下载本地模型

BGE-M3 与 Reranker 默认走本地路径，仓库不包含权重。项目自带两个下载脚本：

```bash
python app/tool/download_bgem3.py    # 下载 BAAI/bge-m3
python app/tool/download_reranker.py # 下载 BAAI/bge-reranker-large
```

> ⚠️ 两个脚本里的目标路径是**硬编码**的（`D:/ai_models/...`），请按自己机器的实际情况修改，
> 并保证 `.env` 中的 `BGE_M3_PATH`、`BGE_RERANKER_LARGE` 与之一致。

### 5. 配置环境变量

复制并编辑根目录的 `.env`（详见[下一节](#配置说明env)）。

> 仓库内的 `.env` 含真实密钥与线上服务地址，**部署前务必全部替换为你自己的**。

### 6. 启动服务

开**两个**终端（两个服务互不依赖，可分开机器部署）：

```bash
# 终端 1：知识库导入服务（:8000）
uv run python -m app.import_process.api.file_import_service

# 终端 2：问答查询服务（:8001）
uv run python -m app.query_process.api.query_service
```

也可以直接 `python app/import_process/api/file_import_service.py`。

### 7. 访问

| 地址 | 说明 |
|---|---|
| http://127.0.0.1:8000/import.html |  handbook 上传页，拖文件进去看进度 |
| http://127.0.0.1:8000/docs | 导入服务 Swagger |
| http://127.0.0.1:8001/chat.html | 聊天问答页 |
| http://127.0.0.1:8001/docs | 查询服务 Swagger |

两个服务默认都绑 `127.0.0.1`（仅本机）。要局域网访问，把 `uvicorn.run(...)` 里的 `host` 改成 `0.0.0.0`，
并同步修改 `import.html` 中的 `API_BASE`（写死为 `http://127.0.0.1:8000`）。

### 8. 走一遍完整流程

```
1. 浏览器打开 http://127.0.0.1:8000/import.html
2. 拖入 doc/hak180产品安全手册.pdf
3. 等待进度条走完 7 个节点（首次会慢，模型冷启动）
4. 打开 http://127.0.0.1:8001/chat.html
5. 问："HAK180 烫金机开机要设多少温度？"
```

---

## 配置说明（.env）

所有配置集中在根目录 `.env`，由 `python-dotenv` 加载，`app/conf/*.py` 用 dataclass 统一封装。

### 大模型（百炼）

| 变量 | 说明 | 示例 |
|---|---|---|
| `OPENAI_API_KEY` | 百炼 API Key，同时用于 LLM、VL、MCP | `sk-xxxxxxxx` |
| `OPENAI_BASE_URL` | OpenAI 兼容端点 | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `LLM_DEFAULT_MODEL` | 主对话模型 | `qwen-flash` |
| `VL_MODEL` | 视觉模型，用于图片生成图注 | `qwen3-vl-flash` |
| `LLM_DEFAULT_TEMPERATURE` | 温度，默认 0.1（求稳定） | `0.1` |
| `MCP_DASHSCOPE_BASE_URL` | 百炼 WebSearch MCP 的 SSE 地址 | `https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/sse` |

### 向量与重排模型

| 变量 | 说明 | 示例 |
|---|---|---|
| `BGE_M3_PATH` | BGE-M3 本地权重目录 | `D:/ai_models/.../BAAI/bge-m3` |
| `BGE_M3` | 模型仓库名（缓存未命中时的下载源） | `BAAI/bge-m3` |
| `BGE_DEVICE` | `cpu` 或 `cuda:0` | `cpu` |
| `BGE_FP16` | 半精度，仅 GPU 建议开 `1` | `0` |
| `BGE_RERANKER_LARGE` | Reranker 本地权重目录 | `D:/ai_models/.../bge-reranker-large` |
| `BGE_RERANKER_DEVICE` | 同上 | `cpu` |
| `BGE_RERANKER_FP16` | 同上 | `0` |

### 存储

| 变量 | 说明 |
|---|---|
| `MILVUS_URL` | Milvus 地址，如 `http://127.0.0.1:19530` |
| `CHUNKS_COLLECTION` | 切片集合名，默认 `kb_chunks` |
| `ITEM_NAME_COLLECTION` | 商品名集合名，默认 `kb_item_names` |
| `EMBEDDING_DIM` | 稠密向量维度，BGE-M3 固定 **1024**，不要改 |
| `MONGO_URL` / `MONGO_DB_NAME` | MongoDB 连接串与库名 |
| `MINIO_ENDPOINT` | `host:port`，注意**不带** `http://` |
| `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` | 访问密钥（默认 `minioadmin`） |
| `MINIO_BUCKET_NAME` | 桶名，默认 `knowledge-base-files` |
| `MINIO_IMG_DIR` | 图片子目录前缀，默认 `/upload-images` |
| `MINIO_SECURE` | `True` 走 HTTPS |

### 文档解析（MinerU）

| 变量 | 说明 |
|---|---|
| `MINERU_API_TOKEN` | [mineru.net](https://mineru.net) 申请的 Bearer Token |
| `MINERU_BASE_URL` | 默认 `https://mineru.net/api/v4` |
| `MINERU_MODEL_SOURCE` / `MODELSCOPE_OFFLINE` | 本地 SDK 模式的模型来源（云端 API 模式用不到） |
| `MD_ROOT_DIR` | Markdown 中间产物目录 |

### 日志

| 变量 | 说明 |
|---|---|
| `LOG_CONSOLE_ENABLE` / `LOG_CONSOLE_LEVEL` | 控制台开关与级别 |
| `LOG_FILE_ENABLE` / `LOG_FILE_LEVEL` | 文件开关与级别（写入 `logs/app_YYYYMMDD.log`） |
| `LOG_FILE_RETENTION` | 保留策略，默认 `7 days`，每天 00:00 轮转 |

### 其他

| 变量 | 说明 |
|---|---|
| `PROJECT_ROOT` | 可选。不配则自动向上查找含 `.env` 的目录作为项目根 |
| `ITEM_NAME_DIAG` | 商品名识别调试开关 |
| `NEO4J_URI` / `NEO4J_USERNAME` / `NEO4J_PASSWORD` / `NEO4J_DATABASE` | Neo4j 连接（当前未被实际使用） |

---

## 目录结构

```
PythonProject16/
├── app/
│   ├── conf/                        # 各外部服务的配置类（dataclass 封装 .env）
│   │   ├── embedding_config.py      #   BGE-M3
│   │   ├── reranker_config.py       #   BGE-Reranker
│   │   ├── lm_config.py             #   百炼大模型
│   │   ├── milvus_config.py         #   Milvus
│   │   ├── minio_config.py          #   MinIO
│   │   ├── mineru_config.py         #   MinerU
│   │   └── bailian_mcp_config.py    #   百炼 MCP
│   ├── core/
│   │   ├── logger.py                # loguru 封装，双输出 + 按天轮转
│   │   └── load_prompt.py           # 读取 prompts/*.prompt 模板并填充变量
│   ├── clients/                     # 外部服务客户端（全部单例）
│   │   ├── milvus_utils.py          #   混合检索请求构造、WeightedRanker 封装
│   │   ├── minio_utils.py           #   桶自动创建 + 匿名只读策略
│   │   ├── mongo_history_utils.py   #   会话历史读写（在用）
│   │   ├── mongo_history_utils_new.py  # 旧版/新版并存，待合并
│   │   └── neo4j_utils.py           #   图谱驱动（未接入流水线）
│   ├── lm/
│   │   ├── lm_utils.py              # ChatOpenAI 客户端缓存工厂（支持 JSON 模式）
│   │   ├── embedding_utils.py       # BGE-M3 单例 + dense/sparse 解析
│   │   └── reranker_utils.py        # FlagReranker 单例
│   ├── import_process/              # ── 离线导入流水线 ──
│   │   ├── agent/
│   │   │   ├── main_graph.py        #   StateGraph 编排（7 节点 + 1 条件边）
│   │   │   ├── state.py             #   ImportGraphState + 默认状态工厂
│   │   │   └── nodes/               #   node_entry / pdf_to_md / md_img /
│   │   │                            #   document_split / item_name_recognition /
│   │   │                            #   bge_embedding / import_milvus
│   │   ├── api/file_import_service.py  # FastAPI：/upload /status/{id} /import.html
│   │   └── page/import.html         #    上传页（原生 HTML）
│   ├── query_process/               # ── 在线问答流水线 ──
│   │   ├── agent/
│   │   │   ├── main_graph.py        #   StateGraph 编排（4 路并行召回 + 融合）
│   │   │   ├── state.py             #   QueryGraphState
│   │   │   └── nodes/               #   item_name_confirm / search_embedding /
│   │   │                            #   search_embedding_hyde / web_search_mcp /
│   │   │                            #   query_kg / rrf / rerank / answer_output
│   │   ├── api/query_service.py     #   FastAPI：/query /stream/{sid} /history
│   │   └── page/chat.html           #    聊天页（SSE 消费端）
│   ├── utils/
│   │   ├── task_utils.py            # 内存态任务进度表 + 节点名中文化
│   │   ├── sse_utils.py             # session → queue 的 SSE 广播
│   │   ├── path_util.py             # PROJECT_ROOT 自动定位
│   │   ├── rate_limit_utils.py      # 外部 API 限速
│   │   ├── normalize_sparse_vector.py
│   │   ├── escape_milvus_string_utils.py
│   │   └── format_utils.py
│   └── tool/
│       ├── download_bgem3.py        # 模型下载脚本
│       └── download_reranker.py
├── prompts/                         # 提示词模板（与代码解耦）
│   ├── item_name_recognition.prompt #   从文件名+切片识别商品名
│   ├── product_recognition_system.prompt
│   ├── rewritten_query_and_itemnames.prompt  # 指代消解 + query 改写
│   ├── hyde_prompt.prompt           #   生成假设性文档
│   ├── image_summary.prompt         #   图片生成 50 字图注
│   └── answer_out.prompt            #   最终答案（含【图片】协议）
├── doc/                             # 示例语料：85 份真实设备手册 PDF
├── output/                          # 导入过程产物（按 日期/UUID/ 分层）
│   └── 20260319/<uuid>/
│       ├── chunks.json              #   切片备份
│       └── <手册名>/                #   MinerU 解析结果 + images/
├── logs/                            # app_YYYYMMDD.log
├── test/                            # 手写验证脚本（非 pytest）
├── .env                             # 环境变量（含密钥，勿提交）
├── pyproject.toml
└── uv.lock
```

---

## 核心流程

### 离线导入：7 个节点

| # | 节点 | 职责 | 关键实现 |
|---|---|---|---|
| 1 | `node_entry` | 判文件类型、置开关、取 `file_title` | 仅支持 `.pdf` / `.md`，其余告警后终止 |
| 2 | `node_pdf_to_md` | PDF → Markdown | MinerU 三步：申请签名链接 → PUT 上传 → 轮询 `batch_id`（3s/次，600s 超时）；解压 ZIP 后按"同名 → `full.md` → 第一个"三级优先挑 MD |
| 3 | `node_md_img` | 图片本地化 + 生成图注 | 只处理 MD 中**实际引用**的图片；Qwen-VL 结合上下文写 ≤50 字图注；上传 MinIO 后回写链接 |
| 4 | `node_document_split` | 切分 | 按 `#`~`######` 切章节（识别代码块，不误判）；>2000 字按"段落→换行→中英标点→空格"二次切；同父标题下 <500 字碎片合并；落盘 `chunks.json` |
| 5 | `node_item_name_recognition` | 识别商品名并写入实体集合 | 取"文件名 + 前 5 个切片"（单切片截 800 字、总预算 2500 字）喂 LLM；结果回填所有切片；商品名向量写入 `kb_item_names`（先删同名再插） |
| 6 | `node_bge_embedding` | 生成双向量 | 文本拼成 `item_name + content` 强化特征；分批编码防 OOM |
| 7 | `node_import_milvus` | 建表 + 幂等写入 | 自动建 Schema/索引；稠密 **HNSW + COSINE**、稀疏 **IP**；按 `item_name` 先删后插；回填自增 `chunk_id` |

**入口条件边**：`is_md_read_enabled` → 直达 `node_md_img`；`is_pdf_read_enabled` → 走 `node_pdf_to_md`；都没开 → `END`。

### 在线问答：10 个节点

| # | 节点 | 职责 |
|---|---|---|
| 1 | `node_item_name_confirm` | **意图网关**：LLM 做指代消解 → 抽 `item_names` + 改写 query → 在 `kb_item_names` 混合检索 → 三档判定 |
| 2 | `node_multi_search` | 哑铃节点，纯分叉 |
| 3 | `node_search_embedding` | 改写后 query 向量化 + `item_name` 过滤，Top5 |
| 4 | `node_search_embedding_hyde` | LLM 先写 300 字"假设答案"，`query + 假设文档` 一起编码再检索 |
| 5 | `node_web_search_mcp` | 百炼 WebSearch MCP（SSE），取 5 条联网结果 |
| 6 | `node_query_kg` | 图谱召回（**当前为 `sleep(1)` 空实现**） |
| 7 | `node_join` | 哑铃节点，纯汇合 |
| 8 | `node_rrf` | 带权 RRF：`score += weight × 1/(60 + rank)`，按 `chunk_id` 去重 |
| 9 | `node_rerank` | BGE-Reranker 打分 + 动态 TopK 断崖截断 |
| 10 | `node_answer_output` | 组 Prompt（12000 字符预算）→ 流式生成 → 抽图片 → 写 Mongo → 推 `final` |

**商品名三档判定（决定是否继续检索）：**

| 相似度 | 处理 | 结果 |
|---|---|---|
| 唯一 > 0.85 | 确认商品 | 进入检索 |
| 多个 > 0.85 | 取同名或最高分 | 进入检索 |
| 0.6 ~ 0.85 | 反问："您是想问以下哪个产品：A、B？" | 直接输出，跳过检索 |
| < 0.6 | 拒答："未找到相关产品，请提供准确型号" | 直接输出，跳过检索 |

> 这一步是系统的"守门员"：既解决了"这个多少钱"这类代词问题，也避免了拿错产品的手册去胡说。

---

## 存储设计

### Milvus：`kb_chunks`（切片集合）

| 字段 | 类型 | 说明 |
|---|---|---|
| `chunk_id` | INT64，主键，auto_id | 自增主键，入库后回填 |
| `content` | VARCHAR(65535) | 切片正文 |
| `title` | VARCHAR(65535) | 切片标题 |
| `parent_title` | VARCHAR(65535) | 父章节标题，用于上下文回溯 |
| `part` | INT8 | 同一父章节下的第几片 |
| `file_title` | VARCHAR(65535) | 源文件名 |
| `item_name` | VARCHAR(65535) | 商品名，**检索路由键** |
| `dense_vector` | FLOAT_VECTOR(1024) | BGE-M3 稠密向量，HNSW + COSINE |
| `sparse_vector` | SPARSE_FLOAT_VECTOR | BGE-M3 稀疏向量，IP |

### Milvus：`kb_item_names`（商品名集合）

`pk`（自增）、`file_title`、`item_name`、`dense_vector(1024)`、`sparse_vector`。
仅用于"用户问的是哪个产品"这一步的路由匹配，权重 **0.8 稠密 / 0.2 稀疏**。

### MongoDB：`chat_message`

```json
{
  "session_id": "sess-xxx",
  "role": "user | assistant",
  "text": "原始内容",
  "rewritten_query": "改写后的问题",
  "item_names": ["HAK180烫金机"],
  "image_urls": ["http://.../xxx.jpg"],
  "ts": "2026-03-19T16:46:41"
}
```
已建复合索引 `(session_id ASC, ts DESC)`。

### MinIO

```
<BUCKET>/
├── pdf_files/YYYYMMDD/<原文件名>          # 上传的原始手册
└── upload-images/<手册名>/<sha256>.jpg    # 从手册抽出的图片（匿名可读）
```

---

## HTTP 接口

### 导入服务 `:8000`

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/import.html` | 上传页 |
| POST | `/upload` | 多文件上传（`form-data`，字段名 `files`），返回 `task_ids[]` |
| GET | `/status/{task_id}` | 任务进度：`status` / `done_list` / `running_list`（中文节点名） |

### 查询服务 `:8001`

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/chat.html` | 聊天页 |
| GET | `/health` | 健康检查 |
| POST | `/query` | 提问。body: `{query, session_id?, is_stream}`。流式返回 `{session_id}`，非流式直接返回 `{answer}` |
| GET | `/stream/{session_id}` | SSE 事件流（`text/event-stream`） |
| GET | `/history/{session_id}?limit=50` | 历史记录 |
| DELETE | `/history/{session_id}` | 清空该会话历史 |

**SSE 事件类型：**

| event | data | 用途 |
|---|---|---|
| `ready` | `{}` | 连接建立 |
| `progress` | `{status, done_list, running_list}` | 节点进度 |
| `delta` | `{delta}` | 大模型增量文本 |
| `final` | `{answer, image_urls}` | 完整答案 + 图片列表 |
| `error` | `{error}` | 异常信息 |

**答案中的图片协议**（前端靠它渲染图）：

```
……正文……
【图片】
http://host/bucket/upload-images/手册名/a.jpg
http://host/bucket/upload-images/手册名/b.jpg
```

---

## 关键参数调优

改这些常量就能调效果，不用动流程：

| 参数 | 位置 | 默认 | 说明 |
|---|---|---|---|
| `DEFAULT_MAX_CONTENT_LENGTH` | `node_document_split.py` | 2000 | 单切片最大字符数，调小召回更精准、上下文更碎 |
| `MIN_CONTENT_LENGTH` | `node_document_split.py` | 500 | 短切片合并阈值，调大可减少碎片 |
| `DEFAULT_ITEM_NAME_CHUNK_K` | `node_item_name_recognition.py` | 5 | 商品名识别看几个切片 |
| `CONTEXT_TOTAL_MAX_CHARS` | `node_item_name_recognition.py` | 2500 | 商品名识别上下文预算 |
| `ranker_weights` | `node_search_embedding*.py` | `(0.8, 0.2)` | 稠密/稀疏权重。型号、参数类问题可调高稀疏权重 |
| `limit` | 同上 | 召回 10 → 返回 5 | 先多召回再筛 |
| `k` | `node_rrf.py` | 60 | RRF 平滑常数，常规不用改 |
| `RERANK_MAX_TOPK` | `node_rerank.py` | 10 | 重排后最多喂给 LLM 几条 |
| `RERANK_GAP_RATIO` / `RERANK_GAP_ABS` | `node_rerank.py` | 0.25 / 0.5 | 断崖阈值，调小=截断更激进 |
| `MAX_CONTEXT_CHARS` | `node_answer_output.py` | 12000 | 最终 Prompt 里的参考资料预算 |

---

## 常见问题排查

**Q：`ModuleNotFoundError: No module named 'agents'`**
装 `openai-agents`（`uv sync` 已包含）。MCP 客户端来自这个包，不是 LangChain。

**Q：导入卡在 `PDF转Markdown`，日志刷"处理中"**
MinerU 云端排队或文件过大。默认轮询上限 600 秒（约适配 600 页），大文件请调大 `step_2_upload_and_poll` 里的 `timeout_seconds`。

**Q：MinerU 报 401 / 403**
`MINERU_API_TOKEN` 过期或未配。Token 在 mineru.net 后台可重新生成。

**Q：导入成功了，但提问总是"未找到相关产品"**
这是最常见的坑，按顺序查：
1. `kb_item_names` 集合里有没有数据（Attu / Milvus UI 看一眼）；
2. 你问的商品名和识别出的商品名差多远——识别结果是"HAK180烫金机"（无空格），问"HAK 180"能匹配上，问"烫金机"可能匹配不上；
3. 阈值 0.85 / 0.6 在 `node_item_name_confirm.py` 的 `step_5_align_item_names`，必要时下调。

**Q：`node_search_embedding` 返回空列表**
它在 `item_names` 为空时**直接 return**，不会做全库检索。所以必须让第 1 步确认到商品名。

**Q：答案里的图片打不开**
MinIO 里的图片是带完整域名的 URL。换环境后 `MINIO_ENDPOINT` 变了但库里存的是旧地址，需要重新导入那份手册。

**Q：首次提问等了很久**
BGE-M3（约 2.2 GB）和 Reranker-large 冷启动加载。设 `BGE_DEVICE=cuda:0` 会明显改善；CPU 模式属正常现象。

**Q：Milvus 连接失败**
`MILVUS_URL` 是 `http://host:19530`。别把 gRPC 端口写成 REST 端口（19530 是 gRPC，9091 是 metrics）。

**Q：日志中文乱码**
日志已强制 `UTF-8`；若 Windows 控制台乱码，执行 `chcp 65001`。

---

## 已知限制与 Roadmap

### 当前已知限制

- **知识图谱召回是空壳**：`node_query_kg` 只有 `time.sleep(1)`，`neo4j_utils.py` 仅提供 driver，从未被调用。架构图上的"四路召回"实际只有三路有效。
- **单进程**：任务表（`task_utils`）与 SSE 队列（`sse_utils`）都是模块级 dict，`uvicorn --workers > 1` 会直接错乱，服务重启后进度全丢。
- **无鉴权**：所有接口裸奔，仅适合内网/本机。
- **无增量更新**：重导同一手册会整份覆盖，不做 diff。
- **前端有死代码**：`chat.html` 里的 `poll()` 与 `/status` 轮询逻辑未被调用（查询服务未提供该接口，实际走 SSE）。
- **两份 Mongo 工具类**：`mongo_history_utils.py` 与 `mongo_history_utils_new.py` 并存。
- **无自动化测试**：`test/` 下是手写脚本，没有 pytest 用例。
- **依赖冗余**：`magic-pdf`、`langchain-community`、`torchvision/torchaudio` 当前代码未实际使用。

### Roadmap

- [ ] **接入 Neo4j**：导入时抽取"产品—部件—操作—警告"关系，查询时做实体关系检索，补齐第四路召回
- [ ] **任务态外置**：`task_utils` / `sse_utils` 换 Redis，支持多 worker 与重启恢复
- [ ] **配置脱敏**：把 `.env` 换成 `.env.example`，密钥走环境变量或密钥管理
- [ ] **增量更新**：按 `file_title` 做版本对比，只重算变更切片
- [ ] **补 pytest**：切片策略、RRF、TopK 截断、商品名判定这四处最值得写单测
- [ ] **接口鉴权**：加 API Key 或 JWT，限制上传大小与类型
- [ ] **效果评估**：接 RAGas，建 50~100 条问答对做回归，量化召回率/忠实性
- [ ] **前端工程化**：两个 HTML 抽成 Vue/React 单页，去掉写死的 `API_BASE`
- [ ] **合并重复模块**：清理 `mongo_history_utils_new.py`，统一异常处理风格（当前节点内大量吞异常，出错要到下游才暴露）

---

## 安全提醒

⚠️ **仓库里的 `.env` 包含真实凭据**，包括百炼 API Key、MinerU Token，以及指向公网 IP 的 Milvus / MongoDB / MinIO 地址（MinIO 仍用默认 `minioadmin`）。

如果要公开或分享这个项目，请务必：

1. 删除 `.env`，改为提交 `.env.example`（值全部留空或写 `your-key-here`）；
2. 轮换已泄露的 API Key 与数据库密码；
3. 确认 `logs/`、`output/` 中不含客户手册的敏感内容（本项目 `output/` 已含解析后的手册正文与图片）；
4. MinIO 的匿名只读策略只应作用于图片目录，不要放到整个桶。

---

## 致谢

- [LangGraph](https://github.com/langchain-ai/langgraph) — 状态图编排
- [BAAI BGE](https://github.com/FlagOpen/FlagEmbedding) — bge-m3 / bge-reranker
- [MinerU](https://github.com/opendatalab/MinerU) — PDF 结构化解析
- [Milvus](https://milvus.io/) — 向量检索
- 阿里云百炼 — 通义千问与 WebSearch MCP

---

<p align="center"><sub>本项目为学习/实践性质的知识库问答系统，未做生产级加固，请勿直接暴露于公网。</sub></p>
