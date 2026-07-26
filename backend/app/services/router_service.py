from app.core.logger import get_logger
from app.services.llm_service import llm_service

logger = get_logger(__name__)


class RouterService:

    def route(
        self,
        history: list,
        question: str
    ) -> str:

        conversation = ""

        for message in history:
            conversation += (
                f"{message['role'].capitalize()}: "
                f"{message['content']}\n"
            )

        prompt = f"""
You are a routing assistant.

Your task is to decide whether the user's latest message
requires searching the uploaded PDF documents.

Return ONLY ONE WORD.

DOCUMENT

or

GENERAL

Choose DOCUMENT if:

- The answer depends on uploaded PDFs.
- The user refers to previous document content.
- The user asks follow-up questions like:
    - explain that
    - tell me more
    - summarize this
    - what does it mean
    - can you elaborate
- The user asks about uploaded files.
- The user asks to summarize, compare, explain,
  extract, or locate information from documents.

Choose GENERAL if:

- Greeting
- Small talk
- Joke
- Thank you
- General programming question
- General knowledge
- Casual conversation

Conversation History:

{conversation}

Latest Question:

{question}

Return ONLY:

DOCUMENT

or

GENERAL
"""

        decision = (
            llm_service.generate(prompt)
            .strip()
            .upper()
        )

        logger.info(
            f"Router decision: {decision}"
        )

        if decision not in [
            "DOCUMENT",
            "GENERAL"
        ]:

            logger.warning(
                "Router returned an invalid decision. "
                "Defaulting to DOCUMENT."
            )

            return "DOCUMENT"

        return decision


router_service = RouterService()