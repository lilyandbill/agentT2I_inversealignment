import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(ENV_PATH)


class APISettings:
    def __init__(self):
        self.project_root = PROJECT_ROOT

        self.caption_provider = os.getenv("CAPTION_PROVIDER", "siliconflow_qwen")
        self.embedding_provider = os.getenv("EMBEDDING_PROVIDER", "siliconflow_qwen")
        self.risk_provider = os.getenv("RISK_PROVIDER", "siliconflow_qwen")
        self.t2i_provider = os.getenv("T2I_PROVIDER", "none")

        self.siliconflow_api_key = os.getenv("SILICONFLOW_API_KEY")
        self.siliconflow_base_url = os.getenv(
            "SILICONFLOW_BASE_URL",
            "https://api.siliconflow.cn/v1",
        )

        self.qwen_embedding_model = os.getenv(
            "QWEN_EMBEDDING_MODEL",
            "Qwen/Qwen3-Embedding-4B",
        )
        self.qwen_vl_model = os.getenv(
            "QWEN_VL_MODEL",
            "Qwen/Qwen3-VL-32B-Instruct",
        )
        self.qwen_risk_model = os.getenv(
            "QWEN_RISK_MODEL",
            "Qwen/Qwen3-VL-32B-Instruct",
        )

        self.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
        self.deepseek_base_url = os.getenv(
            "DEEPSEEK_BASE_URL",
            "https://api.deepseek.com",
        )
        self.deepseek_risk_model = os.getenv(
            "DEEPSEEK_RISK_MODEL",
            "deepseek-chat",
        )

        self.use_api_cache = os.getenv("USE_API_CACHE", "true").lower() == "true"
        self.api_cache_dir = PROJECT_ROOT / os.getenv(
            "API_CACHE_DIR",
            "outputs/api_cache",
        )

        self.max_retries = int(os.getenv("MAX_RETRIES", "3"))
        self.retry_sleep_seconds = float(os.getenv("RETRY_SLEEP_SECONDS", "2"))

    def require_siliconflow(self):
        if not self.siliconflow_api_key:
            raise ValueError("SILICONFLOW_API_KEY is missing in .env")

    def require_deepseek(self):
        if not self.deepseek_api_key:
            raise ValueError("DEEPSEEK_API_KEY is missing in .env")