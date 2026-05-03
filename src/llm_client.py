# src/llm_client.py
from openai import OpenAI
import json
from .app_settings import AppSettings

class LLMClient:
    def __init__(self):
        # 初始化客户端
        self.client = OpenAI(api_key=AppSettings.API_KEY, base_url=AppSettings.BASE_URL)
    
    # --- 新增通用接口 ---
    def chat_completion(self, prompt, system_role="You are a helpful assistant."):
        """
        通用的 LLM 调用接口，供 IntentManager 使用
        """
        try:
            response = self.client.chat.completions.create(
                model=AppSettings.MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_role},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1 # 保持低温度以获得稳定判定
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"[LLM Error] Generic chat failed: {e}")
            return ""

    def extract_intent(self, user_query):
        """
        发送 Prompt 并解析 JSON，提取结构化意图
        """
        # --- 关键修改：明确告知 LLM 提取所有关键词，并在示例中展示多词情况 ---
        prompt = f"""
        You are an expert academic search assistant.
        Analyze the user query: "{user_query}".

        ### Core Task: Split "Entity" and "Aspect"
        Users often combine the Subject (Entity) and the Field (Aspect) in one phrase. 
        **You MUST split them.**

        ### Guidelines (Strict):
        1. **Split Entity and Scientific Field**:
           - ❌ BAD: ["China mountain chemistry"] (Mixed)
           - ❌ BAD: ["chemical composition of China mountains"] (Natural language)
           - ✅ GOOD: ["China Mountains", "Geochemistry"] (Entity + Field)
           - ✅ GOOD: ["Himalayas", "Petrology", "Tectonics"]

        2. **Preserve Proper Nouns (Entities)**:
           - Keep geographic names and specific formations as ONE string.
           - "South China Sea", "Yellow River", "Tibetan Plateau".
           - Do NOT split "China Mountains" into "China", "Mountains".

        3. **Standardize Scientific Terms**:
           - Map vague terms to precise Geological fields.
           - "composition" / "chemistry" -> **"Geochemistry"**
           - "rocks" / "stone" -> **"Petrology"**
           - "history" / "age" -> **"Geochronology"** or **"Geological Evolution"**
           - "structure" -> **"Structural Geology"** or **"Tectonics"**

        4. **Limit**: Max 3-5 keywords. You can only add one new word that do not occur in the user's query. And the new word shall be added only when it's necessary. With the best expectation, you should not add new words.

        ### Examples:
        - Input: "chemistry behind China Mountains"
          Output: {{"keywords": ["China Mountains", "Geochemistry"], ...}}
        
        - Input: "how old is the Atlantic Ocean"
          Output: {{"keywords": ["Atlantic Ocean", "Geochronology", "Geological Evolution"], ...}}

        - Input: "granite formation in Japan"
          Output: {{"keywords": ["Granite", "Japan", "Petrogenesis"], ...}}

        ### Output JSON:
        {{
            "keywords": ["Term1", "Term2", ...],
            "institution": null,
            "year_start": null,
            "year_end": null
        }}
        """
        try:
            response = self.client.chat.completions.create(
                model=AppSettings.MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0 # 温度设为0，让输出更稳定
            )
            content = response.choices[0].message.content
            
            # 清洗一下返回内容，防止包含 ```json ``` 标记
            content = content.replace("```json", "").replace("```", "").strip()
            
            return json.loads(content)
            
        except json.JSONDecodeError:
            print(f"[LLM Error] Failed to parse JSON. Raw content: {content}")
            # 降级处理：提取失败时，把整个查询当做关键词
            return {"keywords": [user_query]}
            
        except Exception as e:
            print(f"[LLM Error] API Call failed: {e}")
            return {"keywords": [user_query]}