from .client import LLMClient

# Backwards compat alias
ZhipuCodingClient = LLMClient

__all__ = ["LLMClient", "ZhipuCodingClient"]
