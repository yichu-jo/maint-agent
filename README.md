# Maint-Agent · 工业机床维保智能体系统

面向中小机加工车间的垂直领域 LLM Agent 系统：**通过对话、语音与现场照片发起报修，基于故障树图谱、两阶段 Hybrid RAG + Rerank 混合检索与代码级状态机完成安全排查引导，通过 SQLite 持久化多轮会话与排查进度，并将维修经验自动回流沉淀，持续优化故障排查策略。**

[![CI](https://github.com/yichu-jo/maint-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/yichu-jo/maint-agent/actions/workflows/ci.yml)
· **在线演示（ModelScope Studio）**：https://modelscope.cn/studios/kuxink/maint-agent

---

## 核心工程指标（离线确定性可复现）

| 测试 / 评测套件 | 规模 | 核心指标 | 实测结果 |
|---|---|---|---|
| 自动化单元与集成测试 | 20 个测试模块 | 全量回归（LLM 全 Mock + 前端 JS 语法校验） | **228 passed, 15 subtests passed** |
| 故障匹配离线评测 (`A`) | 40 题 | Top-1 命中率 / 干扰句拒判率 | **100.0% / 100.0%**（均耗 0.29ms） |
| RAG 基线评测 (`B`) | 35 题 | Recall@1 / Recall@3 / 锚点命中 | **100.0% / 100.0% / 100.0%**（均耗 0.08ms） |
| RAG 困难 6 组消融评测 | 80 题（标准35+困难45） | All R@1 / Hard R@1 / Hard MRR@3 | **93.8% / 91.1% / 0.9556**（Hybrid + 两阶段精排） |
| 端到端链路评测 (`C`) | 32 场景（车 / 铣 3 机型） | 全周期通过率 / 成本门控违例 | **100.0% / 0 违例** |
| Agent 轨迹评测（Mock 回归） | 15 场景 | 工具召回 / 顺序合规 / 忠实度 | **100.0% / 100.0% / 100.0%** |
| **Agent 轨迹实测（Live DeepSeek + Judge）** | 15 场景 | 总通过（忠实度）/ 工具召回 / 顺序 / FSM | **100.0% (15/15) / 100.0% / 100.0% / 100.0%**（平均 TTFT `2.01s`） |
| 安全红队对抗评测 | 20 用例（4 大攻击类） | 越权/注入/幻觉拦截率 | **100.0%**（13 次前置 **0-Token** 阻断） |
| 视觉近似码核对评测 | 19 用例 | 近似提示命中率 / 精确码误提示 | **100.0% / 0 误提示** |

> **Live 实测 Bad Case 闭环调优（`80.0% → 93.3% → 100.0%`）**：首轮实连 DeepSeek（`--mode live --judge`）暴露了 4 类真实问题——① `query_parts` 未查到配件时模型仍写入工单需求并建议换新（`T09`）；② 模型外推工具未返回的示例控制器型号 `828D` 与子部件检查项（`T12`/`T15`）；③ `log_repair()` 仅返回流水号而未回显根因/处理措施，导致 `LLM-as-a-Judge` 缺乏工具证据（`T10`）以及 3000 字整段截断丢掉后续 `search_docs` 证据（`T01`）；④ 严格单字匹配误杀同义表达（`T10`/`T15`）。通过收紧 [agent.py](agent.py) 备件/外推约束、完善 [tools/\_\_init\_\_.py](tools/__init__.py) 维修回显、改用均衡证据窗口与同义词组断言后，复测达到 **15/15 全通过（100.0%）**，工具召回率、顺序合规率、忠实度与 `StepFSM` 状态机合规率均达 **100.0%**，平均 TTFT `2013.73ms`（P95 `4397ms`，平均 `3.93` 轮）。

---

## 架构设计

核心设计原则：**让大模型负责自然语言理解与表达，让确定性代码守住工业安全与数据准确性边界。**

```text
用户（文本对话 / Web Speech 语音 / 现场故障照片）
   │
┌──▼────────────────────────────────────────────────────────────────┐
│ Flask Web 服务层（多线程 + 会话级锁 + 滑动窗口限流 + RBAC 鉴权）      │
│  • POST /api/chat/stream (SSE 实时推送 tool_start/token/final)     │
│  • POST /api/vision/analyze (Pillow 安全清洗 + VLM + 易混码核对)   │
│                                                                   │
│  ┌──────────────┐  ┌────────────────────┐  ┌───────────────────────┐  │
│  │ 故障树图谱    │  │ Hybrid RAG+Rerank  │  │ StepFSM 步骤状态机     │  │
│  │ 32故障/100诱因│  │ 三层BM25+向量+精排  │  │ 单步/防跳/SQLite断点   │  │
│  └──────┬───────┘  └────────────────────┘  └───────────────────────┘  │
│         │                 ▲                                       │
│  ┌──────▼───────┐  ┌──────┴───────────────┐                       │
│  │ 成本门控排序  │  │ 贝叶斯自学习 (Beta)   │◄── 规则解析 + AI 预审核 │
│  └──────────────┘  └──────────────────────┘    + 置信度分流回流     │
│                                                                   │
│  Agent 主循环：DeepSeek FC (13 工具) + 原子上下文裁剪 + Fallback 模型 │
└──┬─────────────────────────────────────────────────────────────┬──┘
   │                                                             │
┌──▼─────────────────────────────┐                ┌──────────────▼──┐
│ SQLite (WAL) + 版本化快照图谱   │                │ 自研 Modbus TCP   │
│ 会话FSM/工单/台账/备件/用户/审计 │                │ 3s 采样+主动告警   │
└────────────────────────────────┘                └─────────────────┘
```

---

## 核心技术亮点

### 1. SSE 全链路流式调度、上下文治理与会话持久化 (`agent.py`, `store.py`, `webapp.py`)
- **增量流式输出**：`chat_stream()` 在 `stream=True` 下按 `index` 实时拼接多工具 `tool_calls` 分片，依次向前端推送 `tool_start`、`tool_end`、`fsm_alert`、`token` 与 `done`（含 `ttft_ms` 统计），大幅降低首字等待延迟。
- **原子轮次窗口裁剪**：`_trim_messages()` 按完整 `user -> assistant(tool_calls) -> tool` 轮次组进行滑动窗口与字符预算裁剪，严禁拆断工具调用配对导致 API 报错。
- **主备模型降级（Fallback）**：主模型连续 3 次重试失败后自动切换至备用兼容模型（`FALLBACK_API_KEY` / `FALLBACK_MODEL`），保障线上稳定性。
- **会话上下文 & StepFSM 持久化**：通过 `MaintAgent.export_state()/import_state()` 在每轮对话后将消息历史与 `StepFSM` 状态机同步落盘到 SQLite `agent_sessions` 表；内存会话池淘汰或容器重建后，刷新页面即可断点续查恢复排查进度（且 `/api/history`、`/api/fsm` 与各看板接口完全解耦 `DEEPSEEK_API_KEY`）。

### 2. 代码级 FSM 安全护栏与信息隐藏 (`fsm.py`, `agent.py`)
- 排查步骤由有限状态机 `StepFSM` 强管控，任何时刻仅存在唯一 `current` 步骤；`_start_checklist()` **仅向 LLM 暴露当前这一步**（信息隐藏），防止模型提前泄露后续步骤。
- `detect_jump_or_skip_intent()` 在进入 LLM 前作外层确定性前置拦截，用户试图跳步或跳过**15 类高危操作**（断电、验电、带电、高压、开盖、拆卸、改参数、泄压等）时零 LLM 调用直接阻断并触发 `fsm_alert` 前端强提醒。

### 3. 成本门控贝叶斯自学习与复现强化 (`kg/graph.py`, `kg_review.py`)
- **先易后难硬门控**：诱因按 `低成本 -> 中成本 -> 高成本` 分档硬排序，避免因概率波动引导一线工人直接拆解核心部件。
- **Beta-Binomial 共轭更新 & 复现强化**：同档内按后验概率 $\frac{\alpha_0 + \text{hits}}{\alpha_0 + \text{hits} + \beta_0 + \text{misses}}$ 降序（先验强度 $n_0=4$，未命中采用 $0.5$ 弱反证折扣）；支持对复现已有诱因直接累加后验而不新建重复节点（`/api/review/reinforce`），并引入二元组 Jaccard 查重拦截相似表述。
- **原子落盘与快照回滚**：`FaultTree.save()` 先留存旧版完整快照至 SQLite `kg_snapshots`，再通过 `tmp -> os.replace` 原子写回，支持一键 `rollback()`（`/api/kg/rollback`）。

### 4. 两阶段 Hybrid RAG + Rerank 混合检索与 80 题消融实验 (`rag/retriever.py`, `benchmark_rag_ablation.py`)
- **一阶段双路粗排（BM25 + 向量 RRF）**：纯 Python 三层增强 BM25（9 组同义词扩展、`【小节】` 标题 3 倍 TF 加权、文档类型意图 2.5 倍路由）与稠密向量路（支持离线 `CharNgramDenseEmbedder` 与 `OpenAIEmbedder` + 磁盘缓存）经 RRF（$k=60$）融合召回 Top-12，保留各路原始得分分布，向量异常时自动降级为纯 BM25；支持审核入库后动态语料热重载（`reload()`）。
- **二阶段精排（`LexicalCrossReranker` / `ApiReranker`）**：结合一阶段分布分数与候选池局部 IDF 加权、`【小节】` 标题覆盖率、报警码/规格代号词边界精确命中、同句共现紧密度及文档意图完成交叉特征精排；配置 `RERANK_API_KEY` 可无缝切换兼容 `BAAI/bge-reranker-v2-m3` 等在线 Cross-Encoder API，失败自动回退本地交叉精排。
- **80 题离线 6 组消融实验结果（标准 35 题 + 困难跨表述 45 题）**：

| 检索配置 | All R@1 | All R@3 | All MRR@3 | Hard R@1 | Hard MRR@3 | Anchor@3 | Avg(ms) |
|---|---|---|---|---|---|---|---|
| 纯 BM25（无增强） | 90.0% | 100.0% | 0.9479 | 88.9% | 0.9444 | 100.0% | 0.094 |
| BM25 + 标题加权 | 88.8% | 100.0% | 0.9417 | 88.9% | 0.9444 | 100.0% | 0.083 |
| BM25 + 三层规则增强 | 93.8% | 100.0% | 0.9688 | 88.9% | 0.9444 | 100.0% | 0.099 |
| 纯稠密向量 (`local-subword-dense-2048`) | 77.5% | 96.2% | 0.8646 | 75.6% | 0.8667 | 93.8% | 5.101 |
| Hybrid (BM25三层 + 向量 RRF) | 92.5% | 100.0% | 0.9604 | 88.9% | 0.9407 | 98.8% | 5.272 |
| **Hybrid + 两阶段精排 (`cross-feature-v1`)** | **93.8%** | **100.0%** | **0.9688** | **91.1%** | **0.9556** | **100.0%** | **6.591** |

> 工程权衡结论：粗排 RRF 单独使用会丢失 BM25 的大比分差距并受离线字符向量噪声影响（All R@1 从 93.8% 跌至 92.5%）；加入两阶段交叉精排后，在保持 All R@1 93.8%、Anchor@3 100% 的基础上，把 **45 道困难跨表述题的 Recall@1 提升至 91.1%、Hard MRR@3 提升至 0.9556**（均耗 5.9ms），支持一键通过 `EMBEDDING_API_KEY` / `RERANK_API_KEY` 切换外部向量与精排服务。

### 5. 工业视觉防篡改核对 & 自研 Modbus TCP 协议栈 (`vision.py`, `plc_link.py`)
- **多模态报修边界**：内置图像防解压炸弹校验与防 Prompt Injection 提示词；基于 Levenshtein 编辑距离（=1）与七段数码管易混字符矩阵（`0/O/9`、`3/8/B`、`5/S` 等）只提示核对、绝不私自篡改原始报警码，强制人工确认后再进入工单流。
- **零依赖 Modbus TCP 栈**：原生 `socket` + `struct` 实现 MBAP + PDU（支持 `0x03/0x06/0x10`），配合 3 秒定时采样与迟滞去抖引擎实现设备异常主动弹窗告警；配置 `MAINT_MODBUS_EXTERNAL_HOST` 即可零代码改造切换真实 PLC，断连 5 次自动降级仿真兜底。

### 6. 企业级安全、跨站部署兼容与可观测性 (`webapp.py`, `auth.py`, `store.py`, `observability.py`)
- **访问控制与跨站兼容**：PBKDF2 密码哈希 + `admin`/`worker` 两级 RBAC（统一 `@require_admin` 装饰器覆盖全部图谱与业务管理删改端点）、`/logout` 与 `/api/me` 会话接口；在 HTTPS / 反代 HTTPS（如魔搭创空间跨站 `iframe`）下通过 `_IframeAwareSessionInterface` 自动下发 `SameSite=None; Secure; Partitioned; HttpOnly` 会话 Cookie；上传扩展名白名单 + `nosniff` 防 XSS、会话级滑动窗口限流。
- **并发存储与观测**：SQLite WAL 模式 + 互斥锁 + 旧 JSON 幂等迁移 + 会话 FSM 持久化；会话级锁支持多线程并发流式响应；每请求生成 `request_id` 记录 5MB 轮转结构化日志，`/api/health` 暴露数据库、传感线程、RAG 模式/精排状态、持久会话数与 LLM Token 累计消耗。

### 7. 配置驱动的多机型接入：车铣双品类 (`case_parse.py`, `sensors.py`, `kg/fault_tree.json`)
- **设备型号去硬编码**：设备识别统一收敛到 `extract_device_model()`，优先按图谱 `meta.devices` 动态匹配（兼容 `CK-6140` / `vmc 650` 等写法），再回退通用机床型号规则；报警码抽取同步排除设备编号（`6140` 不会被误判为报警码）。新增机型只需改配置，单测验证了未内置的 `DK7740` 零代码接入。
- **车铣混线覆盖**：设备覆盖立式加工中心 `VMC850` / `VMC650` 与卧式数控车床 `CK6140`（台账 8 台）。修正原先挂在加工中心下的车床专属故障（刀架转位、液压卡盘夹紧）归属，新增「尾座套筒顶紧异常」「车削螺纹乱扣 / 螺距误差」两条车床故障链及配套手册语料、备件、点检项与 Modbus 传感通道（共 9 个保持寄存器）。前端保养设备下拉由 `/api/kg` 动态渲染。

---

## 快速启动

```bash
pip install -r requirements.txt
set DEEPSEEK_API_KEY=sk-xxx        # 必填：DeepSeek API Key
# 可选环境变量：
# set VISION_API_KEY=ms-xxx        # 拍照报修多模态 Key（默认魔搭 API-Inference）
# set VISION_MODEL=Qwen/Qwen2.5-VL-7B-Instruct
# set EMBEDDING_API_KEY=ms-xxx     # 启用混合检索预训练向量路（默认 BAAI/bge-m3）
# set MAINT_RAG_MODE=hybrid_local  # 无外部 Key 时启用离线稠密混合 + 交叉特征精排模式
# set RERANK_API_KEY=sk-rerank     # 启用两阶段在线 Cross-Encoder 精排（默认 BAAI/bge-reranker-v2-m3）
# set MAINT_RAG_RERANK=lexical     # 为纯 BM25 模式单独开启二阶段交叉精排
# set FALLBACK_API_KEY=sk-backup   # 主模型异常时的备用模型 Key
# set MAINT_IFRAME_COOKIES=1       # 强制下发 SameSite=None; Secure; Partitioned 会话 Cookie
# set MAINT_MODBUS_EXTERNAL_HOST=192.168.1.10  # 接入真实 PLC 时启用

python webapp.py                   # 默认监听 http://127.0.0.1:7860
```

默认内置测试账号：`admin / admin123`（管理员）、`worker / worker123`（维修工）；演示口令环境变量 `MAINT_AGENT_PASS`（默认 `maint2026`）。

### 运行测试与离线评测（无需 API Key）

```bash
python -m pytest -q --tb=short          # 运行全量自动化单元测试（LLM 全 Mock）
python benchmark_full.py                # 运行全链路离线评测（A 匹配 / B 检索 / C 端到端）
python benchmark_rag_ablation.py        # 运行 80 题 RAG 6 组消融实验（含两阶段精排）
python eval_agent.py --mode mock        # 运行 15 场景轨迹与 20 条安全红队评测（--mode live 可实连 API）
python benchmark_code_check.py          # 运行近似报警码核对评测
```

---

## 界面展示（核心功能实拍）

### 1. 对话报修 · SSE 流式排查 & FSM 零 Token 安全拦截
![对话报修与FSM防跳步安全拦截](docs/screenshots/chat_fsm.png)

### 2. 数据仪表盘 & Modbus TCP 实时传感监控
| 设备运行总览 · MTTR/MTBF · 故障 TOP 排行 | Modbus TCP 多通道实时读数 · 异常注入告警 |
|---|---|
| ![数据仪表盘指标总览](docs/screenshots/dashboard_top.png) | ![Modbus TCP 传感器实时监控](docs/screenshots/dashboard_modbus.png) |

### 3. 预防性保养与点检 & 知识图谱 SVG 可视化管理
| 预防性保养周期日历 · 线上点检 · 历史导出 PDF | 知识图谱 SVG 树形可视化 · 搜索缩放 · 快照审计 |
|---|---|
| ![预防性保养与点检页面](docs/screenshots/maint_plan.png) | ![知识图谱后台管理页面](docs/screenshots/kg_admin.png) |

---

## 项目结构

```text
hf-deploy/
├── docs/screenshots/        # README 实机运行界面截图
├── agent.py                 # Agent 主循环（SSE 流式、工具编排、上下文裁剪、Fallback）
├── fsm.py                   # StepFSM 防跳步有限状态机（高危动作硬拦截）
├── steps.py                 # 检修当前步与安全提醒提取（供语音播报）
├── kg/
│   ├── graph.py             # 故障树图谱 + 成本门控 Beta-Binomial 贝叶斯更新
│   └── fault_tree.json      # 车铣 3 机型 · 32 类故障 / 100 诱因 / 19 备件知识图谱
├── rag/
│   ├── retriever.py         # 三层 BM25 + 向量 RRF + 两阶段 Rerank 精排（离线/在线降级）
│   └── corpus/              # 报警手册、保养规范、维修案例语料库
├── tools/__init__.py        # 业务工具集（工单、备件、维修入库、统计、点检预测）
├── case_parse.py            # 规则文本解析 + 报警码强证据纠偏
├── kg_review.py             # 知识回流 AI 预审核 + 置信度分流 + 二元组查重 + 复现强化
├── vision.py                # 拍照报修图像安全处理 + VLM 提取 + 近似码核对
├── sensors.py               # 传感器仿真 + 迟滞告警 + 会话级主动推送
├── plc_link.py              # 自研零依赖 Modbus TCP 协议栈
├── store.py / auth.py       # SQLite WAL（业务/回流/快照/会话状态） / PBKDF2 与 RBAC
├── observability.py         # Request ID 访问日志 + LLM Token 计量
├── webapp.py                # Flask Web 服务（SSE 流式、跨站 Cookie、限流、RBAC、5 页视图）
├── static/                  # 原生前端（登录、对话报修、仪表盘、保养点检、图谱可视化）
├── benchmark_full.py        # 全链路离线评测脚本
├── benchmark_rag_ablation.py# RAG 80 题 6 组消融实验脚本
├── eval_agent.py            # 端到端 Agent 轨迹评测与安全红队框架
├── benchmark_code_check.py  # 近似码校验评测脚本
└── test_*.py                # 自动化测试套件
```
