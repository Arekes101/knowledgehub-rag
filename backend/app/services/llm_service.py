from google import genai
from dotenv import load_dotenv
import os
from app.core.config import settings

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = settings.GEMINI_MODEL


class LLMService:

    def generate(self, prompt: str) -> str:
        """
        Generate a response from Gemini.
        """

        response = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )

        return response.text


llm_service = LLMService()