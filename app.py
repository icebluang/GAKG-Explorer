# app.py
import streamlit as st
import sys
import os
import time
import json

# 确保能找到 src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.agent import SearchAgent
from src.intent_manager import IntentManager
from src.context_builder import ContextBuilder
from src.deep_agent import QwenAgentTeam
from src.app_settings import AppSettings

# --- 页面配置 ---
st.set_page_config(
    page_title="Acemap Deep Research",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 自定义 CSS 美化 ---
st.markdown("""
<style>
    .main-header {font-size: 2.5rem; color: #4CAF50; text-align: center; margin-bottom: 1rem;}
    .step-box {background-color: #f0f2f6; padding: 15px; border-radius: 10px; margin-bottom: 10px;}
    .paper-card {border: 1px solid #e0e0e0; padding: 10px; border-radius: 5px; margin-bottom: 5px; background: white;}
    .highlight {color: #d63384; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

# --- 侧边栏 ---
with st.sidebar:
    st.image("https://acemap.info/images/logo-acemap.png", width=200) # 假装有个Logo
    st.title("Deep Research Agent")
    st.markdown("---")
    st.markdown("""
    **核心功能:**
    - 🧠 **SIS-Rank** 图谱增强检索
    - 🕸️ **Intent-Aware** 意图识别
    - 📄 **Full-Text** 深度爬取
    - 🤖 **Qwen-Agent** 自动综述
    """)
    st.markdown("---")
    st.info(f"Model: {AppSettings.MODEL_NAME}")

# --- 主界面 ---
st.markdown('<div class="main-header">🌍 Acemap Deep Research Engine</div>', unsafe_allow_html=True)

# 状态管理
if "report_content" not in st.session_state:
    st.session_state.report_content = None
if "context_ready" not in st.session_state:
    st.session_state.context_ready = False

# 输入框
query = st.text_input("请输入您的研究课题 (例如: 'China Mountain' 或 'Groundwater Pollution'):", placeholder="探索未知的学术领域...")

# 启动按钮
if st.button("🚀 开始深度研究", type="primary"):
    if not query:
        st.warning("请输入课题！")
        st.stop()

    # 清除旧状态
    st.session_state.report_content = None
    st.session_state.context_ready = False
    
    # === Step 1: 意图分析 ===
    st.markdown("### 🧠 Step 1: 意图分析与关键词提取")
    status_1 = st.status("正在分析查询意图...", expanded=True)
    
    with status_1:
        # 1.1 关键词提取
        st.write("正在调用 Agent 提取核心实体...")
        search_agent = SearchAgent()
        parsed = search_agent.parse(query)
        grounded_kws = parsed['search_params']['keywords_grounded']
        final_query_kws = grounded_kws if grounded_kws else parsed['search_params']['keywords_raw']
        st.success(f"提取关键词: **{final_query_kws}**")
        
        # 1.2 意图判定
        st.write("正在判定研究深度...")
        intent_mgr = IntentManager()
        intent_res = intent_mgr.analyze_intent(query)
        mode = intent_res.get('mode', 'OVERVIEW')
        reason = intent_res.get('reason', '')
        
        st.info(f"研究模式: **{mode}**")
        st.caption(f"判定理由: {reason}")
        
    status_1.update(label="Step 1 完成", state="complete", expanded=False)

    # === Step 2: 检索与数据流 ===
    st.markdown("### 🔍 Step 2: 图谱增强检索 & 全文获取")
    status_2 = st.status("正在执行 Deep Research 数据流...", expanded=True)
    
    context_path = None
    
    with status_2:
        builder = ContextBuilder()
        
        # 这里的 generate_context 需要稍微改一下，因为原来的 print 在网页看不到
        # 我们最好能让 ContextBuilder 返回一些中间数据，或者我们直接在这里重写部分逻辑
        # 为了简单，我们直接调用，假设控制台有输出，网页只显示结果
        
        st.write("1. **Hybrid Search**: 正在进行 SIS-Rank 权威度检索...")
        st.write("2. **Enricher**: 正在补全缺失摘要...")
        st.write("3. **PDF Crawler**: 正在尝试下载全文...")
        
        # 调用核心逻辑
        # 注意：这里会比较慢，需要用户耐心等待
        try:
            # 捕获日志或进度（这里简化处理，直接跑）
            context_content, context_path = builder.generate_context(final_query_kws, intent=mode)
            
            if context_path and os.path.exists(context_path):
                st.session_state.context_ready = True
                
                # 读取生成的 context 简单展示一下论文列表
                # 这里我们简单解析一下 context 文件或者让 builder 返回 papers
                # 假设 context_str 包含论文信息
                
                st.success("数据获取成功！")
            else:
                st.error("未获取到有效数据，请重试。")
                st.stop()
                
        except Exception as e:
            st.error(f"发生错误: {e}")
            st.stop()
            
    status_2.update(label="Step 2 数据流完成", state="complete", expanded=False)

    # === Step 3: Agent 写作 ===
    st.markdown("### 🤖 Step 3: Qwen Agent 深度写作")
    
    report_placeholder = st.empty()
    
    if st.session_state.context_ready:
        with st.spinner("首席分析师正在规划大纲... 资深撰稿人正在写作..."):
            team = QwenAgentTeam()
            
            # 为了能在网页上实时流式输出，我们需要修改 deep_agent.py 或者在这里截获输出
            # 目前 OpenAI SDK 的 run 通常是阻塞的。
            # 我们可以简单地让它跑完，然后展示结果。
            
            # 运行 Agent (注意：这会生成文件到 reports/)
            team.run(context_path, mode=mode)
            
            # 读取生成的报告
            report_file = AppSettings.BASE_DIR / "reports" / "Deep_Research_Final.md"
            if os.path.exists(report_file):
                with open(report_file, 'r', encoding='utf-8') as f:
                    report_text = f.read()
                st.session_state.report_content = report_text
            else:
                st.error("报告生成失败，未找到输出文件。")

# --- 结果展示区 ---
if st.session_state.report_content:
    st.divider()
    st.subheader("📑 深度研究报告 (Deep Research Report)")
    
    # 渲染 Markdown
    st.markdown(st.session_state.report_content)
    
    # 下载按钮
    st.download_button(
        label="📥 下载报告 (Markdown)",
        data=st.session_state.report_content,
        file_name="deep_research_report.md",
        mime="text/markdown"
    )