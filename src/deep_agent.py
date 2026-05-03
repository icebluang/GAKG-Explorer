import os
import json
import re
from typing import List
from openai import OpenAI
from duckduckgo_search import DDGS
from colorama import Fore, Style, init
from .app_settings import AppSettings

# 初始化颜色打印
init(autoreset=True)

class QwenAgentTeam:
    def __init__(self):
        self.client = OpenAI(
            api_key=AppSettings.API_KEY,
            base_url=AppSettings.BASE_URL
        )
        self.model = AppSettings.MODEL_NAME
        self.searcher = DDGS()
        
        self.output_dir = AppSettings.BASE_DIR / "reports"
        os.makedirs(self.output_dir, exist_ok=True)

    def _chat(self, messages: List[dict], temperature: float = 0.7) -> str:
        """统一的 LLM 调用接口"""
        try:
            # FIX: 修正了 Fore.DIM 为 Style.DIM，或者直接用 Style.BRIGHT 替代
            print(f"{Style.DIM}正在调用模型: {self.model}...{Style.RESET_ALL}")
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"{Fore.RED}API 调用失败: {e}{Style.RESET_ALL}")
            # 返回空字符串以便后续逻辑判断
            return ""

    def _search_web(self, query: str) -> str:
        """
        [修改版] 联网搜索工具
        不再使用本地爬虫库，而是利用阿里云 Qwen 模型自带的 'enable_search' 功能。
        """
        print(f"{Fore.CYAN}[联网搜集员] 正在调用云端搜索: {query}{Style.RESET_ALL}")
        
        # 提示词让模型直接输出针对该查询的搜索综述
        prompt = f"请利用互联网搜索关于'{query}'的详细信息，列出关键事实、数据和来源。无需寒暄，直接输出搜索综述。"

        try:
            # 关键修改：调用 chat.completions.create 时加入 extra_body
            response = self.client.chat.completions.create(
                model=self.model,  # 建议使用 qwen-plus 或 qwen-max 以获得更好的搜索整合能力
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5,   # 搜索任务不需要太高的随机性
                # 阿里 API 特有参数：开启搜索
                extra_body={
                    "enable_search": True 
                }
            )
            
            result = response.choices[0].message.content
            
            # 格式化一下输出，方便 Writer 阶段引用
            return f"### 来自云端搜索 ({query}):\n{result}\n\n"
            
        except Exception as e:
            print(f"{Fore.RED}云端搜索失败: {e}{Style.RESET_ALL}")
            return f"针对 '{query}' 的搜索失败。\n"

    def run(self, context_file_path: str, mode: str = "DEEP_DIVE"):
        """执行深度研究全流程
        mode: 'OVERVIEW' (概览) 或 'DEEP_DIVE' (深挖)
        """
        
        full_path = AppSettings.BASE_DIR / context_file_path
        print(f"{Fore.BLUE}正在读取上下文文件: {full_path}{Style.RESET_ALL}")
        
        if not os.path.exists(full_path):
            print(f"{Fore.RED}文件不存在，请先运行 main.py 生成 context。{Style.RESET_ALL}")
            return

        with open(full_path, 'r', encoding='utf-8') as f:
            raw_context = f.read()
            # 简单截断以防 token 溢出
            context_snippet = raw_context[:30000] 

        # --- 改动：根据 mode 动态构建 Prompt ---
        if mode == "OVERVIEW":
            role_desc = "你是一位科普作家和宏观战略分析师。"
            task_desc = "重点在于梳理该领域的发展脉络、核心概念定义和未来宏观趋势。**不要**陷入过于微观的化学/物理细节，除非它们是理解整体的关键。"
        else: # DEEP_DIVE
            role_desc = "你是一位资深的硬核科研人员。"
            task_desc = "重点在于挖掘具体的技术参数、实验数据差异、微观机理和深层因果关系。请尽可能展现专业深度。"



        # --- 阶段 1: 规划 (Planner) ---
        print(f"\n{Fore.YELLOW}=== 阶段 1: 首席分析师 (Planner) ==={Style.RESET_ALL}")
        print(f"\n🚀 [Mode] 当前运行模式: {mode}")
        plan_prompt = f"""
        {role_desc}
        你是一份深度研究报告的首席架构师。以下是用户提供的本地文献库摘要（部分）：
        
        {context_snippet[:5000]}...
        
        任务：
        1. {task_desc}
        2. 分析现有材料的核心主题。
        3. 制定一份逻辑严密的万字长文大纲。
        4. 判断现有材料中缺失了什么关键数据，列出 3 个需要通过搜索引擎查询的具体问题。
        
        请以 JSON 格式返回最后一部分的搜索问题，格式必须严格如下：
        {{"search_queries": ["问题1", "问题2", "问题3"]}}
        其余部分用 Markdown 格式输出。
        """
        
        plan_response = self._chat([{"role": "user", "content": plan_prompt}])
        if not plan_response:
            print(f"{Fore.RED}错误: 规划阶段返回为空，终止任务。{Style.RESET_ALL}")
            return

        print(f"{Fore.GREEN}分析师报告:\n{plan_response[:500]}... (略显示){Style.RESET_ALL}")

        # 提取搜索词
        queries = []
        try:
            # 增强正则匹配的健壮性
            json_match = re.search(r'\{"search_queries":\s*\[(.*?)\]\}', plan_response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                queries = json.loads(json_str)["search_queries"]
        except Exception as e:
            print(f"{Fore.RED}提取搜索词失败，将跳过搜索步骤: {e}{Style.RESET_ALL}")

        # --- 阶段 2: 补充 (Researcher) ---
        web_knowledge = ""
        if queries:
            print(f"\n{Fore.YELLOW}=== 阶段 2: 信息搜集员 (Researcher) ==={Style.RESET_ALL}")
            for q in queries:
                # 修改点：直接传入 query，不需要 max_results 参数了
                web_knowledge += self._search_web(q)
        else:
             print(f"\n{Fore.YELLOW}=== 阶段 2: 未检测到搜索需求，跳过联网 ==={Style.RESET_ALL}")

        # --- 阶段 3: 撰写 (Writer) ---
        print(f"\n{Fore.YELLOW}=== 阶段 3: 资深撰稿人 (Writer) ==={Style.RESET_ALL}")
        write_prompt = f"""
        你是一位资深科技作家。请基于“本地文献库”和“最新联网搜索结果”撰写一份深度报告。
        
        【写作大纲及分析】
        {plan_response}
        
        【最新联网补充信息】
        {web_knowledge}
        
        【本地文献库 (核心素材)】
        {context_snippet}
        
        要求：
        1. 必须保留学术引用（如 [Paper ID: 1] 或 [Web Search]）。
        2. 深度整合本地数据和网络数据，不要简单罗列。
        3. 语言风格：专业、客观、深入的中文学术风格。
        """
        draft_content = self._chat([{"role": "user", "content": write_prompt}], temperature=0.5)
        if not draft_content:
             print(f"{Fore.RED}错误: 写作阶段返回为空，终止任务。{Style.RESET_ALL}")
             return

        # --- 阶段 4: 审阅 (Reviewer) ---
        print(f"\n{Fore.YELLOW}=== 阶段 4: 审稿人 (Reviewer) ==={Style.RESET_ALL}")
        review_prompt = f"""
        请审阅以下草稿，修正逻辑漏洞，优化段落连接，并输出最终版本。
        
        {draft_content}
        """
        final_report = self._chat([{"role": "user", "content": review_prompt}])

        # 保存
        report_path = self.output_dir / "Deep_Research_Final.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(final_report)
        
        print(f"\n{Fore.GREEN}🎉 报告已生成: {report_path}{Style.RESET_ALL}")

def run_agent():
    agent = QwenAgentTeam()
    # 注意这里路径要和 main.py 生成的一致
    agent.run("data/deep_research_context.txt") # 确保路径前缀正确

if __name__ == "__main__":
    run_agent()