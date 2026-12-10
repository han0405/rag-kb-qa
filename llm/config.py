"""LLM settings. Edit the defaults here, or override them with environment variables."""
import os

MODEL = os.environ.get("RAG_LLM_MODEL", "qwen2.5:3b")          # any model pulled into Ollama
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
TEMPERATURE = float(os.environ.get("RAG_LLM_TEMPERATURE", "0"))
NUM_CTX = int(os.environ.get("RAG_LLM_NUM_CTX", "4096"))
TIMEOUT_S = float(os.environ.get("RAG_LLM_TIMEOUT_S", "120"))
MAX_TOKENS = int(os.environ.get("RAG_LLM_MAX_TOKENS", "160"))   # caps runaway repetition
SEED = 0
