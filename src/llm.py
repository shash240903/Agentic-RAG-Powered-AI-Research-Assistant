# src/llm.py

from langchain_community.llms import Ollama
import json

class OllamaLLM:
    """
    Wrapper around LangChain's Ollama LLM to provide
    single-turn, chat, and structured generation.
    """

    def __init__(self, model: str = "llama3.1", temperature: float = 0.7, max_tokens: int = 512):
        self.llm = Ollama(model=model)
        self.temperature = temperature
        self.max_tokens = max_tokens

    def invoke(self, prompt: str) -> str:
        """
        Generate text from a single prompt.
        """
        return self.llm.invoke(prompt)

    def chat(self, messages: list[dict]) -> str:
        """
        Simulate a chat-style conversation by flattening messages.
        """
        prompt = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in messages])
        return self.invoke(prompt)

    def generate(self, prompt: str, system: str = None, json_schema: dict = None) -> dict | str:
        """
        Generate structured or unstructured text.
        - If json_schema is provided, attempts to return valid JSON.
        - Otherwise returns plain text.
        """
        full_prompt = ""
        if system:
            full_prompt += f"SYSTEM: {system}\n\n"
        full_prompt += f"USER: {prompt}"

        output = self.invoke(full_prompt)

        if json_schema:
            try:
                # Extract JSON from output
                return json.loads(output.strip())
            except json.JSONDecodeError:
                return {"error": "Failed to parse JSON", "raw_output": output}

        return output
