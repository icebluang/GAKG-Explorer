# src/llm_agent.py
from openai import OpenAI
from typing import List, Dict
from src.app_settings import AppSettings  # 导入你的配置

class ResearchLLM:
    """
    负责调用大模型进行深度阅读和写作
    使用 OpenAI SDK 兼容阿里云 Qwen 模型
    """
    def __init__(self):
        # 初始化 OpenAI 客户端，指向阿里云的 Base URL
        self.client = OpenAI(
            api_key=AppSettings.API_KEY,
            base_url=AppSettings.BASE_URL
        )
        self.model = AppSettings.MODEL_NAME

    def _build_context(self, papers: List[Dict]) -> str:
        """将论文列表转换为模型可读的上下文文本"""
        context = ""
        for i, p in enumerate(papers):
            # 处理缺失数据，避免 'None' 出现在 Prompt 中
            title = p.get('display_name') or p.get('title') or "Unknown Title"
            abstract = p.get('abstract') or "No abstract available."
            doi = p.get('doi') or "N/A"
            
            # 如果有外部补全的标记，可以在这里强调
            source_tag = "[Enriched]" if p.get('is_enriched') else ""

            context += f"""
            ### Paper {i+1} {source_tag}
            **Title**: {title}
            **DOI**: {doi}
            **Abstract**: 
            {abstract}
            --------------------------------------------------
            """
        return context

    def generate_deep_research_report(self, papers: List[Dict], topic: str) -> str:
        """
        核心方法：生成深度研究报告
        """
        if not papers:
            return "❌ 没有提供足够的文献数据，无法生成报告。"

        print(f"[*] LLM Agent 正在阅读 {len(papers)} 篇文献并撰写报告 (Model: {self.model})...")

        # 1. 准备上下文
        papers_context = self._build_context(papers)

        # 2. 构建 Prompt
        # System Prompt: 设定人设
        system_prompt = """
        你是一名世界顶尖的学术研究员和技术分析师。你的专长是根据提供的文献摘要撰写深度综述报告（Deep Research Report）。
        你的写作风格应当：客观、逻辑严密、结构清晰，并能够敏锐地发现不同文献之间的联系与矛盾。
        """

        # User Prompt: 具体任务
        user_prompt = f"""
        请针对主题 **"{topic}"**，基于以下提供的文献片段（Abstracts），撰写一份深度研究报告。

        【参考文献数据】
        {papers_context}

        【报告撰写要求】
        1. **执行摘要 (Executive Summary)**: 用简练的语言概括这些文献共同解决的核心问题及主要进展。
        2. **关键技术路线对比 (Technical Comparison)**: 
           - 不要简单罗列每篇论文。
           - 请横向对比不同研究（例如：Paper 1 和 Paper 3 使用了类似的方法，但 Paper 2 提出了反驳）。
           - 归纳出当前领域存在的几大技术流派。
        3. **挑战与未来方向**: 基于文献中提到的局限性，总结未来的研究机会。
        4. **引用规范**: 在提及具体观点时，必须标注来源，格式如 [Paper 1], [Paper 3]。
        5. **输出格式**: 使用 Markdown 格式，包含清晰的层级标题。

        请现在开始撰写报告：
        """

        try:
            # 3. 调用 API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7, # 0.7 适合兼顾创造性和准确性的写作
                # max_tokens=2000, # 可选，根据需要限制输出长度
            )
            
            # 4. 提取结果
            content = response.choices[0].message.content
            return content

        except Exception as e:
            error_msg = f"⚠️ LLM 调用失败: {str(e)}"
            print(error_msg)
            return error_msg