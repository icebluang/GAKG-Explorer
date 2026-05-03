# main_integrated.py
import sys
import os
from colorama import Fore, Style, init

# 确保能找到 src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.agent import SearchAgent          # 1. 关键词提取
from src.intent_manager import IntentManager # 2. 意图粗细分析
from src.context_builder import ContextBuilder # 3. 原 main_pdf.py 逻辑
from src.deep_agent import QwenAgentTeam   # 4. 写报告

init(autoreset=True)

def main():
    print(f"{Fore.CYAN}=== Acemap Deep Research Integration ==={Style.RESET_ALL}")
    
    while True:
        user_query = input(f"\n{Fore.GREEN}请输入研究课题 (q退出): {Style.RESET_ALL}").strip()
        if user_query.lower() == 'q':
            break
        if not user_query: 
            continue

        # --- Step 1: 关键词提取 (Agent) ---
        print(f"{Fore.YELLOW}Step 1: LLM语义分析提取...{Style.RESET_ALL}")
        search_agent = SearchAgent()
        parsed = search_agent.parse(user_query)
        intent_mgr = IntentManager()
        grounded_kws = parsed['search_params']['keywords_grounded']
        final_query_kws = grounded_kws if grounded_kws else parsed['search_params']['keywords_raw']
        
        print(f"   - 检索关键词: {final_query_kws}")
        
        # --- Step 2: 意图粗细判定 (IntentManager) ---
        print(f"{Fore.YELLOW}Step 2: 判定研究深度...{Style.RESET_ALL}")
        
        intent_res = intent_mgr.analyze_intent(user_query)
        
        mode = intent_res.get('mode', 'OVERVIEW')
        reason = intent_res.get('reason', '')
        print(f"   - 模式: {Fore.RED}{mode}{Style.RESET_ALL} (理由: {reason})")
        print(mode)
        # --- Step 3: 数据获取与 Context 生成 (调用原 main_pdf.py 逻辑) ---
        print(f"{Fore.YELLOW}Step 3: 执行 Deep Research 数据流 (搜索/补全/爬取)...{Style.RESET_ALL}")
        builder = ContextBuilder()
        # 这里传入 list 或 str 均可，取决于 search_engine 的支持，建议传 list
        _, context_path = builder.generate_context(final_query_kws,intent = mode)
        
        if not context_path:
            print(f"{Fore.RED}❌ 流程中断：未获取到有效数据。{Style.RESET_ALL}")
            continue
            
        # --- Step 4: 生成报告 (Deep Agent) ---
        print(f"{Fore.YELLOW}Step 4: 撰写分析报告...{Style.RESET_ALL}")
        team = QwenAgentTeam()
        # 传入 mode，让 Agent 知道该写多深
        team.run(context_path, mode=mode)
        
        print(f"\n{Fore.GREEN}🎉 流程结束！请查看 reports/ 目录下的报告。{Style.RESET_ALL}")

if __name__ == "__main__":
    main()