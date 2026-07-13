"""
Uses Telethon's EXPLICIT async API, bound to ONE event loop that app.py creates
once per Streamlit session and stores in st.session_state, then reuses across
every rerun via run_until_complete().

Why not Telethon's "sync convenience" mode (no async/await)? It looks simpler
but implicitly calls asyncio.get_event_loop() per call, and under Streamlit's
rerun model that doesn't reliably return the same loop object the client
originally connected on — which surfaces as:
    "The asyncio event loop must not change after connection"
Owning the loop explicitly and always driving Telethon through it from the
same thread (Streamlit keeps one persistent thread per session) avoids this.
Never call asyncio.run() anywhere in this file — that creates and closes a
new loop every time, which is the exact bug being avoided here.
"""

import hashlib
import json
import asyncio
from pathlib import Path
from typing import List, Optional

from telethon import TelegramClient
from telethon.errors import SessionPasswordNeededError, FloodWaitError
from telethon.tl.types import Chat, Channel

from connectors.base import BasePlatformConnector, GroupMeta
from core.schema import UnifiedMessage, Platform, MediaType

SESSION_DIR = Path("data/sessions")
CHECKPOINT_DIR = Path("data/checkpoints")


class TelegramConnector(BasePlatformConnector):
    def __init__(self, api_id: int, api_hash: str, phone: str,
                 loop: asyncio.AbstractEventLoop):
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        self.phone = phone
        session_name = hashlib.sha256(phone.encode()).hexdigest()[:16]
        self.session_path = str(SESSION_DIR / session_name)
        self.loop = loop
        self.client = TelegramClient(self.session_path, api_id, api_hash, loop=loop)
        self._phone_code_hash: Optional[str] = None

    # ---------- Multi-step auth flow (drives app.py's GATEWAY -> CODE_SENT stages) ----------

    def is_session_cached(self) -> bool:
        return Path(self.session_path + ".session").exists()

    async def connect(self) -> None:
        await self.client.connect()

    async def is_authorized(self) -> bool:
        return await self.client.is_user_authorized()

    async def send_code(self) -> None:
        result = await self.client.send_code_request(self.phone)
        self._phone_code_hash = result.phone_code_hash

    async def submit_code(self, code: str) -> bool:
        """Returns True if login is complete. Returns False only when a 2FA
        password is still required."""
        try:
            await self.client.sign_in(self.phone, code, phone_code_hash=self._phone_code_hash)
            return True
        except SessionPasswordNeededError:
            return False

    async def submit_password(self, password: str) -> None:
        await self.client.sign_in(password=password)

    async def authenticate(self) -> bool:
        await self.connect()
        return await self.is_authorized()

    # ---------- Data retrieval ----------

    async def list_groups(self) -> List[GroupMeta]:
        groups = []
        async for dialog in self.client.iter_dialogs():
            entity = dialog.entity
            if isinstance(entity, (Chat, Channel)):
                groups.append(GroupMeta(
                    group_id=str(dialog.id),
                    group_name=dialog.name,
                    platform=Platform.TELEGRAM,
                    member_count=getattr(entity, "participants_count", None),
                ))
        return groups

    def _load_checkpoint(self, group_id: str) -> int:
        path = CHECKPOINT_DIR / f"{group_id}.json"
        if path.exists():
            return json.loads(path.read_text()).get("last_message_id", 0)
        return 0

    def _save_checkpoint(self, group_id: str, last_message_id: int) -> None:
        path = CHECKPOINT_DIR / f"{group_id}.json"
        path.write_text(json.dumps({"last_message_id": last_message_id}))

    async def fetch_messages(self, group_id: str, limit: int = 100,
                              offset_id: int = 0) -> List[UnifiedMessage]:
        """Fetches up to `limit` NEW messages since the last checkpoint. Returns
        a materialized list (not a generator — across an `await` boundary a lazy
        generator can't be driven piecemeal by run_until_complete() the way a
        plain sync generator could). Call in a loop until it returns empty to
        walk the full history in chunks:

            while True:
                batch = run_async(connector.fetch_messages(group_id, limit=200))
                if not batch:
                    break
                ...ingest batch...
        """
        entity = await self.client.get_entity(int(group_id))
        checkpoint = offset_id or self._load_checkpoint(group_id)
        latest_id_seen = checkpoint
        count = 0
        results: List[UnifiedMessage] = []

        try:
            async for message in self.client.iter_messages(entity, min_id=checkpoint, reverse=True):
                if count >= limit:
                    break
                if not message.text and not message.media:
                    continue

                sender = message.sender
                sender_name = (getattr(sender, "first_name", None)
                                or getattr(sender, "title", None) or "Unknown")

                media_type = MediaType.NONE
                if message.photo:
                    media_type = MediaType.IMAGE
                elif message.video:
                    media_type = MediaType.VIDEO
                elif message.document:
                    media_type = MediaType.DOCUMENT

                results.append(UnifiedMessage(
                    message_id=str(message.id),
                    platform=Platform.TELEGRAM,
                    group_id=group_id,
                    group_name=getattr(entity, "title", str(group_id)),
                    sender_id=str(message.sender_id) if message.sender_id else "unknown",
                    sender_name=sender_name,
                    timestamp=message.date,
                    text_content=message.text or "",
                    media_type=media_type,
                    reply_to_id=str(message.reply_to_msg_id) if message.reply_to_msg_id else None,
                    raw_metadata={"has_media": message.media is not None},
                ))
                latest_id_seen = max(latest_id_seen, message.id)
                count += 1
        except FloodWaitError as e:
            await asyncio.sleep(e.seconds + 1)

        self._save_checkpoint(group_id, latest_id_seen)
        return results

    async def download_media(self, message: UnifiedMessage, dest_dir: str) -> Optional[str]:
        if message.media_type == MediaType.NONE:
            return None
        Path(dest_dir).mkdir(parents=True, exist_ok=True)
        tg_message = await self.client.get_messages(int(message.group_id), ids=int(message.message_id))
        if tg_message and tg_message.media:
            return await self.client.download_media(tg_message, file=dest_dir)
        return None

    async def disconnect(self) -> None:
        await self.client.disconnect()