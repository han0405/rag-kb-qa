"""Minimal Ollama chat client over HTTP (no API key; the model runs locally)."""
import requests

from . import config


class OllamaClient:
    def __init__(self, model=None, host=None, temperature=None, num_ctx=None, timeout_s=None):
        self.model = model or config.MODEL
        self.host = (host or config.HOST).rstrip("/")
        self.options = {"temperature": config.TEMPERATURE if temperature is None else temperature,
                        "num_ctx": num_ctx or config.NUM_CTX, "seed": config.SEED,
                        "num_predict": config.MAX_TOKENS}
        self.timeout_s = timeout_s or config.TIMEOUT_S

    def chat(self, messages, json_mode=False) -> str:
        body = {"model": self.model, "messages": messages, "stream": False, "options": self.options}
        if json_mode:
            body["format"] = "json"
        r = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout_s)
        r.raise_for_status()
        return r.json()["message"]["content"]

    def available(self) -> bool:
        try:
            tags = requests.get(f"{self.host}/api/tags", timeout=3).json()
        except requests.RequestException:
            return False
        return any(m["name"] == self.model or m["name"].split(":")[0] == self.model for m in tags.get("models", []))
