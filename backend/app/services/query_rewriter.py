from app.core.logger import get_logger
from app.services.llm_service import llm_service

logger = get_logger(__name__)


class QueryRewriter:

    def rewrite(self, history, current_question: str) -> str:

        if not history:
            return current_question

        conversation = ""

        for message in history:
            conversation += (
                f"{message['role'].capitalize()}: "
                f"{message['content']}\n"
            )

        prompt = f"""
You are a query rewriting assistant.

Your task is to rewrite the user's latest question into a standalone question.

Rules:
- Preserve the original meaning.
- If the question depends on previous conversation, include the missing context.
- If it is already standalone, return it unchanged.
- Return ONLY the rewritten question.

Conversation:
{conversation}

Current Question:
{current_question}
"""

        rewritten = llm_service.generate(prompt)

        logger.info(
            f"Query rewritten: '{current_question}' -> '{rewritten}'"
        )

        return rewritten.strip()


query_rewriter = QueryRewriter()