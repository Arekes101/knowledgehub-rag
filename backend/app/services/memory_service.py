from collections import defaultdict

from app.core.logger import get_logger

logger = get_logger(__name__)


class MemoryService:

    def __init__(self):
        self._conversations = defaultdict(list)

    def add_user_message(self, session_id: str, message: str):
        self._conversations[session_id].append(
            {
                "role": "user",
                "content": message
            }
        )

    def add_assistant_message(self, session_id: str, message: str):
        self._conversations[session_id].append(
            {
                "role": "assistant",
                "content": message
            }
        )

    def get_history(self, session_id: str):
        return self._conversations.get(session_id, [])

    def clear_history(self, session_id: str):
        self._conversations.pop(session_id, None)


memory_service = MemoryService()