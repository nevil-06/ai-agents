# llm_client.py
class LLMClientWrapper:
    def __init__(self, provider="openai", api_key=None, model="gpt-4"):
        self.provider = provider
        self.api_key = api_key
        self.model = model
        if provider == "openai":
            import openai
            self.client = openai.AsyncOpenAI(api_key=api_key)
        elif provider == "anthropic":
            import anthropic
            self.client = anthropic.AsyncAnthropic(api_key=api_key)
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    async def chat(self, messages, temperature=0.1):
        if self.provider == "openai":
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature
            )
            return response.choices[0].message.content
        elif self.provider == "anthropic":
            response = await self.client.messages.create(
                model=self.model,
                messages=messages,
                temperature=temperature
            )
            return response.content[0].text
