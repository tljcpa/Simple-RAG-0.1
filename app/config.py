import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv

# --- 智能加载 .env (核心修复) ---
# 既然 Windows 喜欢保存成 GBK，我们就让它支持 GBK
try:
    # 先尝试标准 UTF-8
    load_dotenv(encoding="utf-8")
except UnicodeDecodeError:
    try:
        # 如果失败，尝试 Windows 默认的 GBK
        load_dotenv(encoding="gbk")
    except Exception:
        # 如果还不行，忽略错误（可能没文件）
        pass
# -----------------------------

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("Config")

class Config:
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / "data"
    DOCS_DIR = DATA_DIR / "docs"
    INDEX_DIR = DATA_DIR / "index"
    
    INDEX_FILE = INDEX_DIR / "faiss.index"
    METADATA_FILE = INDEX_DIR / "metadata.pkl"
    
    ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY")
    OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
    
    LLM_MODEL = os.getenv("LLM_MODEL", "glm-4-flash")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "embedding-3")
    EMBEDDING_DIM = 2048
    
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", 8000))

    def __init__(self):
        if not self.ZHIPU_API_KEY or "your_key" in self.ZHIPU_API_KEY:
            logger.critical("[FATAL] ZHIPU_API_KEY not configured in .env file!")
            sys.exit(1)
            
        self._init_directories()
    
    def _init_directories(self):
        self.DOCS_DIR.mkdir(parents=True, exist_ok=True)
        self.INDEX_DIR.mkdir(parents=True, exist_ok=True)

settings = Config()