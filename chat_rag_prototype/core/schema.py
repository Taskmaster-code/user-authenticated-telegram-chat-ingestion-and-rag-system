from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from datetime import datetime


class Platform(str, Enum):
    TELEGRAM = "telegram"
    DISCORD = "discord"
    WHATSAPP = "whatsapp"


class MediaType(str, Enum):
    NONE = "none"
    IMAGE = "image"
    VIDEO = "video"
    DOCUMENT = "document"


@dataclass
class UnifiedMessage:
    message_id: str            # native ID; synthetic hash for WhatsApp
    platform: Platform
    group_id: str
    group_name: str
    sender_id: str
    sender_name: str
    timestamp: datetime         # UTC
    text_content: str
    media_type: MediaType = MediaType.NONE
    media_local_path: Optional[str] = None
    media_description: Optional[str] = None
    reply_to_id: Optional[str] = None
    raw_metadata: dict = field(default_factory=dict)