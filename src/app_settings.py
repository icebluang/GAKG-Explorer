# src/app_settings.py
import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env
# 强制指定 .env 路径为项目根目录
BASE_DIR = Path(__file__).parent.parent
env_path = BASE_DIR / ".env"
load_dotenv(dotenv_path=env_path)

class AppSettings:
    BASE_DIR = BASE_DIR
    
    # 这里的定义必须存在
    API_KEY = os.getenv("OPENAI_API_KEY")
    BASE_URL = os.getenv("OPENAI_BASE_URL")
    MODEL_NAME = os.getenv("LLM_MODEL_NAME", "qwen-plus") 
    DATA_PATH = BASE_DIR / "data/gakg_subset.parquet"

# 调试打印，确认加载成功
print(f"✅ Settings loaded. Key exists: {bool(AppSettings.API_KEY)}")