"""A fake language model used ONLY to test that the CrewAI wiring works. It is not Gemini."""
import re
from crewai import BaseLLM


class FakeLLM(BaseLLM):
    def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None, from_agent=None, response_model=None):
        text = messages if isinstance(messages, str) else " ".join(str(m.get("content", "")) for m in messages)
        ids = re.findall(r"^([A-D]\d{2}) \|", text, flags=re.M)
        return '{"space": "%s"}' % (ids[0] if ids else "A01")

    def supports_function_calling(self):
        return False
