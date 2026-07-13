from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

from core.schema import UnifiedMessage, Platform


@dataclass
class GroupMeta:
    group_id: str
    group_name: str
    platform: Platform
    member_count: Optional[int] = None


class BasePlatformConnector(ABC):
    """CORRECTION from an earlier version of this file: this interface was
    originally written synchronous on the assumption that would sidestep
    asyncio issues under Streamlit. In practice Telethon's implicit sync mode
    breaks under Streamlit's rerun model ("event loop must not change after
    connection"), so connectors are async and driven through one explicit,
    session-persistent event loop from app.py's run_async() helper instead.
    See telegram_connector.py's module docstring for the full explanation."""

    @abstractmethod
    async def authenticate(self) -> bool: ...

    @abstractmethod
    async def list_groups(self) -> List[GroupMeta]: ...

    @abstractmethod
    async def fetch_messages(self, group_id: str, limit: int = 100,
                              offset_id: int = 0) -> List[UnifiedMessage]: ...

    @abstractmethod
    async def download_media(self, message: UnifiedMessage, dest_dir: str) -> Optional[str]: ...

    @abstractmethod
    async def disconnect(self) -> None: ...