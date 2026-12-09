# Maint-Agent · 工业机床维保智能体系统

面向中小机加工车间的垂直领域 LLM Agent 系统：**通过对话、语音与现场照片发起报修，基于知识图谱、BM25 检索与代码级状态机完成安全排查引导，并将维修经验自动回流沉淀，持续优化故障排查策略。**

[![CI](https://github.com/yichu-jo/maint-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/yichu-jo/maint-agent/actions/workflows/ci.yml)

---

## 核心工程指标（离线确定性可复现）

| 测试 / 评测套件 | 规模 | 核心指标 | 实测结果 |
|---|---|---|---|
| 自动化单元与集成测试 | 16 个测试模块 | 全量回归（LLM 全 Mock） | **全绿通过（CI 门禁强制）** |
| 故障匹配离线评测 (`A`) | 40 题 | Top-1 命中率 / 干扰句拒判率 | **100% / 100%**（均耗 0.33ms） |
| RAG 检索离线评测 (`B`) | 35 题 | Recall@1 / Recall@3 / 锚点命中 | **100% / 100% / 100%**（均耗 0.06ms） |
| 端到端链路评测 (`C`) | 30 场景 | 全周期通过率 / 成本门控违例 | **100% / 0 违例** |
| 视觉近似码核对评测 | 19 用例 | 近似提示命中率 / 精确码误提示 | **100% / 0 误提示** |

> 评测体系在图谱扩容（13 类 → 30 类故障）过程中定位并修复了 **5 个真实缺陷**（硬切块跨小节串扰、通用词误命中、词汇鸿沟、意图偏差、引用标签缺失），全部纳入回归测试集。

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
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────────────┐  │
│  │ 故障树图谱    │  │ BM25 检索器   │  │ StepFSM 步骤状态机       │  │
│  │ 30故障/94诱因 │  │ 三层规则增强  │  │ 单步推进/跳步拦截/高危禁跳 │  │
│  └──────┬───────┘  └──────────────┘  └─────────────────────────┘  │
│         │                 ▲                                       │
│  ┌──────▼───────┐  ┌──────┴───────────────┐                       │
│  │ 成本门控排序  │  │ 贝叶斯自学习 (Beta)   │◄── 规则解析 + AI 预审核 │
│  └──────────────┘  └──────────────────────┘    + 置信度分流回流     │
│                                                                   │
│  Agent 主循环：DeepSeek FC (13 工具) + 原子上下文裁剪 + Fallback 模型 │
└──┬─────────────────────────────────────────────────────────────┬──┘
   │                                                             │
┌──▼───────────────────────┐                      ┌──────────────▼──┐
│ SQLite (WAL) + 版本化图谱 │                      │ 自研 Modbus TCP   │
│ 工单/台账/备件/用户/审计   │                      │ 3s 采样+主动告警   │
└──────────────────────────┘                      └─────────────────┘
```

---

## 核心技术亮点

### 1. SSE 全链路流式调度与上下文治理 (`agent.py`)
- **增量流式输出**：`chat_stream()` 在 `stream=True` 下按 `index` 实时拼接多工具 `tool_calls` 分片，依次向前端推送 `tool_start`、`tool_end`、`fsm_alert`、`token` 与 `done`（含 `ttft_ms` 统计），大幅降低首字等待延迟。
- **原子轮次窗口裁剪**：`_trim_messages()` 按完整 `user -> assistant(tool_calls) -> tool` 轮次组进行滑动窗口与字符预算裁剪，严禁拆断工具调用配对导致 API 报错。
- **主备模型降级（Fallback）**：主模型连续 3 次重试失败后自动切换至备用兼容模型（`FALLBACK_API_KEY` / `FALLBACK_MODEL`），保障演示与线上稳定性。

### 2. 代码级 FSM 安全护栏 (`fsm.py`)
- 排查步骤由有限状态机 `StepFSM` 强管控，任何时刻仅存在唯一 `current` 步骤。
- 用户试图跳步确认或跳过**15 类高危操作**（断电、验电、带电、高压、开盖、拆卸、改参数、泄压等）时，代码层直接拒绝并触发 `fsm_alert` 前端强提醒，杜绝模型被用户话术诱导放行。

### 3. 成本门控贝叶斯自学习 (`kg/graph.py`)
- **先易后难硬门控**：诱因按 `低成本 -> 中成本 -> 高成本` 分档硬排序，避免因概率波动引导一线工人直接拆解核心部件。
- **Beta-Binomial 共轭更新**：同档内按后验概率 $\frac{\alpha_0 + \text{hits}}{\alpha_0 + \text{hits} + \beta_0 + \text{misses}}$ 降序（先验强度 $n_0=4$，未命中采用 $0.5$ 弱反证折扣），每次维修回流自动进化排查顺序。

### 4. 纯 Python 三层增强 BM25 检索 (`rag/retriever.py`)
- 无外部向量库依赖，基于字符二元组与 `【小节】` 语义边界切块实现毫秒级可解释检索与原文引用溯源。
- 融合**领域同义词扩展（9 组口语→规范词）**、**小节标题 3 倍 TF 加权**与**文档类型意图路由（2.5 倍加成）**，将 35 题 Recall@1 从 88.6% 提升至 100%。

### 5. 工业视觉防篡改核对 & 自研 Modbus TCP 协议栈 (`vision.py`, `plc_link.py`)
- **多模态报修边界**：内置图像防解压炸弹校验与防 Prompt Injection 提示词；基于 Levenshtein 编辑距离（=1）与七段数码管易混字符矩阵（`0/O/9`、`3/8/B`、`5/S` 等）只提示核对、绝不私自篡改原始报警码，强制人工确认后再进入工单流。
- **零依赖 Modbus TCP 栈**：原生 `socket` + `struct` 实现 MBAP + PDU（支持 `0x03/0x06/0x10`），配合 3 秒定时采样与迟滞去抖引擎实现设备异常主动弹窗告警；配置 `MAINT_MODBUS_EXTERNAL_HOST` 即可零代码改造切换真实 PLC，断连 5 次自动降级仿真兜底。

### 6. 企业级安全与可观测性 (`webapp.py`, `auth.py`, `store.py`, `observability.py`)
- **访问控制与防护**：PBKDF2 密码哈希 + `admin`/`worker` 两级 RBAC（统一 `@require_admin` 装饰器覆盖全部图谱与业务管理删改端点）、上传扩展名白名单 + `nosniff` 防 XSS、会话级滑动窗口限流。
- **并发存储与观测**：SQLite WAL 模式 + 互斥锁 + 旧 JSON 幂等迁移；会话级锁支持多线程并发流式响应；每请求生成 `request_id` 记录 5MB 轮转结构化日志，`/api/health` 暴露数据库、传感线程与 LLM Token 累计消耗。

---

## 快速启动

```bash
pip install -r requirements.txt
set DEEPSEEK_API_KEY=sk-xxx        # 必填：DeepSeek API Key
# 可选环境变量：
# set VISION_API_KEY=ms-xxx        # 拍照报修多模态 Key（默认魔搭 API-Inference）
# set VISION_MODEL=Qwen/Qwen2.5-VL-7B-Instruct
# set FALLBACK_API_KEY=sk-backup   # 主模型异常时的备用模型 Key
# set MAINT_MODBUS_EXTERNAL_HOST=192.168.1.10  # 接入真实 PLC 时启用

python webapp.py                   # 默认监听 http://127.0.0.1:7860
```

默认内置测试账号：`admin / admin123`（管理员）、`worker / worker123`（维修工）；演示口令环境变量 `MAINT_AGENT_PASS`（默认 `maint2026`）。

### 运行测试与离线评测（无需 API Key）

```bash
python -m pytest -q --tb=short     # 运行全量自动化单元测试（LLM 全 Mock）
python benchmark_full.py           # 运行全链路离线评测（A 匹配 / B 检索 / C 端到端）
python benchmark_code_check.py     # 运行近似报警码核对评测
```

---

## 项目结构

```text
hf-deploy/
├── agent.py                 # Agent 主循环（SSE 流式、工具编排、上下文裁剪、Fallback）
├── fsm.py                   # StepFSM 防跳步有限状态机（高危动作硬拦截）
├── steps.py                 # 检修当前步与安全提醒提取（供语音播报）
├── kg/
│   ├── graph.py             # 故障树图谱 + 成本门控 Beta-Binomial 贝叶斯更新
│   └── fault_tree.json      # 30 类故障 / 94 诱因 / 17 备件知识图谱
├── rag/
│   ├── retriever.py         # 纯 Python BM25 + 三层确定性检索增强
│   └── corpus/              # 报警手册、保养规范、维修案例语料库
├── tools/__init__.py        # 业务工具集（工单、备件、维修入库、统计、点检预测）
├── case_parse.py            # 规则文本解析 + 报警码强证据纠偏
├── kg_review.py             # 知识回流 AI 预审核 + 置信度分流 + 冲突检测
├── vision.py                # 拍照报修图像安全处理 + VLM 提取 + 近似码核对
├── sensors.py               # 传感器仿真 + 迟滞告警 + 会话级主动推送
├── plc_link.py              # 自研零依赖 Modbus TCP 协议栈
├── store.py / auth.py       # SQLite WAL 存储层 / PBKDF2 用户鉴权与 RBAC
├── observability.py         # Request ID 访问日志 + LLM Token 计量
├── webapp.py                # Flask Web 服务（SSE 流式、限流、RBAC、4 业务页）
├── static/                  # 原生前端（对话报修、仪表盘、保养点检、图谱可视化）
├── benchmark_full.py        # 全链路离线评测脚本
├── benchmark_code_check.py  # 近似码校验评测脚本
└── test_*.py                # 自动化测试套件
```
