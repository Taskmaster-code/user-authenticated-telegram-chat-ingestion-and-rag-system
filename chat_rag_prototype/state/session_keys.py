"""Canonical st.session_state keys. Import these constants everywhere in app.py —
never hardcode the string literal — so a typo can't silently create a second,
disconnected copy of a key."""

AUTH_STAGE = "auth_stage"
TELETHON_CLIENT = "telethon_client"
PHONE_NUMBER = "phone_number"
SELECTED_MODEL = "selected_model"
DIALOG_LIST = "dialog_list"
ACTIVE_GROUP_ID = "active_group_id"
CHAT_HISTORY = "chat_history"              # dict[group_id] -> list[(role, text)]
INGESTED_GROUPS = "ingested_groups"        # set of group_ids embedded this session
EVENT_LOOP = "event_loop"                  # one asyncio loop, reused across reruns


class AuthStage:
    GATEWAY = "GATEWAY"
    CODE_SENT = "CODE_SENT"
    AUTHENTICATED = "AUTHENTICATED"


def init_session_state(st) -> None:
    """Call once at the top of app.py, every rerun. Idempotent — only fills in
    keys that don't exist yet, so it never resets state mid-session."""
    defaults = {
        AUTH_STAGE: AuthStage.GATEWAY,
        TELETHON_CLIENT: None,
        PHONE_NUMBER: "",
        SELECTED_MODEL: "llama3.2",
        DIALOG_LIST: [],
        ACTIVE_GROUP_ID: None,
        CHAT_HISTORY: {},
        INGESTED_GROUPS: set(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value