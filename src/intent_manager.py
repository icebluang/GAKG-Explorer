# src/intent_manager.py
import json
from .llm_client import LLMClient

class IntentManager:
    def __init__(self):
        # 复用已有的 LLMClient
        self.llm = LLMClient()

    def analyze_intent(self, user_query: str) -> dict:
        """
        分析用户意图的颗粒度。
        返回: {'mode': 'OVERVIEW' | 'DEEP_DIVE', 'reason': str}
        """
        prompt = f"""
        Analyze the granularity of the user query: "{user_query}"
        
        Classify into two modes:
        1. "OVERVIEW": General definitions, history, or broad landscape.
           - Trigger words: "history", "what is", "overview", "introduction".
           - Strategy: Broad summary.

        2. "DEEP_DIVE": Specific mechanisms, chemical/physical composition, data comparisons, or technical analysis.
           - **Crucial Triggers**: "composition", "consist of", "chemistry", "mechanism", "how does X work", "data", "efficiency", "dating", "process".
           - If the user asks about the **structure, ingredients, or inner workings** of something, it is DEEP_DIVE.

        Output strictly valid JSON:
        {{
            "mode": "OVERVIEW" or "DEEP_DIVE",
            "reason": "Brief explanation"
        }}
        """
        
        res = self.llm.chat_completion(prompt, system_role="You are a research intent classifier.")
        
        # 简单的清洗和解析逻辑
        try:
            res = res.replace("```json", "").replace("```", "").strip()
            data = json.loads(res)
            return data
        except:
            # 默认回退到 OVERVIEW
            return {"mode": "OVERVIEW", "reason": "Default fallback"}