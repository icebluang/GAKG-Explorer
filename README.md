- # GAKG-Explorer: Intelligent Geoscience Literature Mining System
  ### 基于图谱降噪算法与多智能体协作的地学文献深度挖掘系统

  > **Team Real Madrid** | Shanghai Jiao Tong University

  ---

  ## 📖 项目简介 (Introduction)

  **GAKG-Explorer** 是一个专为地学领域打造的智能科研系统。针对通用学术搜索（如 Acemap）在地学领域存在的**“迷信高频通用词”**、**“缺乏专业语境”**以及**“阅读分析断层”**等痛点，我们提出了一套全新的解决方案。

  本项目创新性地融合了 **SIS-Rank (Semantic-Inverse-Specificity Rank)** 图挖掘算法与 **LLM Multi-Agent** 架构，实现了从 **“精准检索”** 到 **“自动阅读”** 再到 **“深度综述”** 的全流程科研自动化。

  ---

  ## 🌟 核心功能 (Key Features)

  ### 1. 🧠 核心算法：SIS-Rank 图谱增强检索
  我们不使用传统的 PageRank，而是自研了 **SIS-Rank** 算法来重塑检索排序：
  *   **特异性稀释 (Specificity Dilution)**：对 "Study", "China", "System" 等高入度通用词进行平方级降权，从源头抑制噪声。
  *   **能量回流 (Self-Retention)**：让能量从通用词回流至 "Mylonite", "Tectonics" 等专业长尾实体，提升专业词权重。
  *   **双重注入游走**：在检索时动态注入 "Geology" 等领域锚点，强行将向量检索的语义空间“拽”回地学领域。

  ### 2. 🤖 Deep Research Agent (深度研究智能体)
  一个由 LLM 驱动的虚拟科研团队，模拟人类研究员的工作流：
  *   **Planner**: 分析用户意图（Overview vs DeepDive），制定调研大纲。
  *   **Searcher**: 结合 SIS-Rank 检索结果与联网信息，查漏补缺。
  *   **Writer**: 基于数万字的文献上下文，撰写结构化、带引用的学术报告。

  ### 3. 🕸️ 全自动数据增强
  *   **摘要补全**: 调用 Semantic Scholar API 补全缺失摘要。
  *   **全文爬取**: 多级回退机制（DOI下载 -> 网页抓取 -> 摘要保底）获取 PDF 全文。

  ---

  ## 📂 项目结构 (Structure)

  ```text
  PROJ_ALL/
  ├── data/                  # 存放 GAKG 数据、索引及生成的上下文
  ├── reports/               # 生成的深度研究报告 (.md)
  ├── src/
  │   ├── app_settings.py    # 全局配置管理
  │   ├── data_loader.py     # ETL：数据清洗与图构建
  │   ├── cal_sisrank.py     # [核心算法] 离线计算 SIS-Rank 权威度与向量
  │   ├── search_engine.py   # [核心算法] 在线语义游走与融合检索
  │   ├── deep_agent.py      # Agent：负责多智能体协作与写作
  │   ├── context_builder.py # 胶水层：串联搜索、爬取与 Context 组装
  │   ├── pdf_crawler.py     # 爬虫：PDF 下载与解析
  │   ├── enricher.py        # 工具：摘要补全
  │   ├── agent.py           # 工具：Query 预处理
  │   ├── intent_manager.py  # 工具：意图分类 (Overview/DeepDive)
  │   └── llm_client.py      # 工具：LLM API 封装
  ├── app.py                 # [入口] Streamlit Web 可视化界面
  ├── integrate_main.py      # [入口] 命令行交互模式
  ├── requirements.txt       # 依赖库
  └── .env                   # 环境变量配置

## 🚀 快速开始 (Quick Start)

### 1. 环境配置

安装依赖：

```
pip install -r requirements.txt
```

在项目根目录创建 .env 文件，填入配置：

```
OPENAI_API_KEY=sk-xxxxxx
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL_NAME=qwen-plus
```

### 2. 数据初始化 (必做)

在首次运行前，需要构建图谱并计算 SIS-Rank 权重（但我们也提供了建好的图）：

```
# 1. 清洗数据并构建图结构
python src/data_loader.py

# 2. 计算 SIS-Rank 权重与节点向量 (核心算法)
python src/cal_sisrank.py
```

### 3. 启动系统

#### 方式 A：Web 可视化界面 (推荐)

提供完整的交互式体验，包含进度条与报告渲染。

```
streamlit run app.py
```

#### 方式 B：命令行模式

适合快速测试与调试。

```
python integrate_main.py
```

------

## ⚙️ 算法与工作流详解

### Step 1: 离线挖掘 (Offline Mining)

src/cal_sisrank.py 会遍历整个 GAKG 图谱。它根据节点的度数计算 **稀释系数** ，并根据边的关系类型（包含关系 vs 交互关系）执行不同的**权重分配**策略。最终生成的 _sis.pkl 文件包含了每个节点在地学领域的“固有权威度”。

### Step 2: 在线检索 (Online Retrieval)

当用户输入查询（如 "China Mountain"）时：

1. **意图识别**：IntentManager 判断你是想看科普还是搞科研。
2. **语义游走**：HybridGraphEngine 利用向量相似度找到入口，并结合 **领域锚点 (Domain Anchors)** 进行随机游走，激活相关子图。
3. **SIS 重排**：将游走热度与 SIS-Rank 权威度相乘，压制通用词，提拔专业实体。

### Step 3: 深度研读 (Deep Reading)

1. **获取全文**：PDFCrawler 尝试下载 Top 20 论文的全文。
2. **生成 Context**：将数十篇论文的标题、摘要、正文片段整合成一份超长上下文。
3. **Agent 写作**：QwenAgentTeam 阅读上下文，引用原文证据，生成最终报告。

## 🛠️ Tech Stack

- **Graph**: NetworkX
- **Embedding**: Sentence-Transformers (all-MiniLM-L6-v2)
- **LLM**: Qwen (via OpenAI SDK)
- **Web**: Streamlit
- **Crawler**: PyMuPDF, Oafuncs, Jina Reader