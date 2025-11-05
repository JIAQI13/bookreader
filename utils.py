import os
import logging
from typing import Optional
import tiktoken

def get_logger(name: str = "hybrid_agentic_rag", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s - %(message)s", "%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def approximate_token_count(text: str, encoding_name: str = "cl100k_base") -> int:
    """
    Approximate token count. cl100k_base is compatible with many models.
    """
    try:
        enc = tiktoken.get_encoding(encoding_name)
        return len(enc.encode(text))
    except Exception:
        # fallback rough estimate
        return max(1, len(text) // 4)