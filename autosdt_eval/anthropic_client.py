import os
from typing import Optional

try:
    import anthropic  # type: ignore
except Exception:
    anthropic = None

MODEL_ALIAS = {
    "claude-code": "claude-sonnet-4-5-20250929",
}

DEFAULT_MODEL = MODEL_ALIAS["claude-code"]


class ClaudeEngine:
    def __init__(self, llm_engine_name: str, api_key: Optional[str] = None, base_url: Optional[str] = None):
        if llm_engine_name in MODEL_ALIAS:
            llm_engine_name = MODEL_ALIAS[llm_engine_name]
        self.model = llm_engine_name
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        base_url = base_url or os.environ.get("ANTHROPIC_API_BASE_URL")
        if not api_key:
            raise ValueError("没有检测到 ANTHROPIC_API_KEY 环境变量，请先设置它。")
        if anthropic is None:
            raise RuntimeError("anthropic 包未安装，请先 `pip install anthropic`")
        self.client = anthropic.Anthropic(api_key=api_key, base_url=base_url)

    def respond(self, user_prompt: str, temperature: float = 0.1, max_tokens: int = 4096) -> str:
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return resp.content[0].text if resp and resp.content else ""
        except Exception as e:
            print(f"Claude API 调用出错: {e}")
            return ""
