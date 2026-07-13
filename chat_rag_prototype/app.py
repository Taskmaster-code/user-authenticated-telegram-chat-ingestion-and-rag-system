import os
import asyncio
import streamlit as st
from dotenv import load_dotenv

from connectors.telegram_connector import TelegramConnector
from core.vector_store import VectorStore
from core.chunker import chunk_messages
from core.embeddings import embed_chunks
from core.rag_engine import answer_query
from llm.model_registry import available_models
from state.session_keys import (
    AUTH_STAGE, TELETHON_CLIENT, PHONE_NUMBER, SELECTED_MODEL, DIALOG_LIST,
    ACTIVE_GROUP_ID, CHAT_HISTORY, INGESTED_GROUPS, EVENT_LOOP,
    AuthStage, init_session_state,
)

load_dotenv()
API_ID = int(os.getenv("TG_API_ID", "0"))
API_HASH = os.getenv("TG_API_HASH", "")

st.set_page_config(page_title="Chat RAG", layout="wide")
init_session_state(st)
vector_store = VectorStore()


def get_event_loop() -> asyncio.AbstractEventLoop:
    """One event loop per Streamlit session, created once and reused across
    every rerun. Never call asyncio.run() elsewhere in this app — that would
    create/close a fresh loop each time, which is exactly what breaks Telethon
    under Streamlit. Always go through this + run_async()."""
    if EVENT_LOOP not in st.session_state:
        st.session_state[EVENT_LOOP] = asyncio.new_event_loop()
    return st.session_state[EVENT_LOOP]


def run_async(coro):
    return get_event_loop().run_until_complete(coro)


def render_gateway():
    st.header("Connect your Telegram account")
    if not API_ID or not API_HASH:
        st.error("TELEGRAM_API_ID / TELEGRAM_API_HASH not found — check your .env file.")
        return

    phone = st.text_input("Phone number (with country code)",
                           value=st.session_state[PHONE_NUMBER])

    if st.button("Send code"):
        st.session_state[PHONE_NUMBER] = phone
        loop = get_event_loop()
        connector = TelegramConnector(API_ID, API_HASH, phone, loop)
        run_async(connector.connect())
        st.session_state[TELETHON_CLIENT] = connector
        if run_async(connector.is_authorized()):
            # Cached session already valid — skip the code step entirely.
            st.session_state[AUTH_STAGE] = AuthStage.AUTHENTICATED
        else:
            run_async(connector.send_code())
            st.session_state[AUTH_STAGE] = AuthStage.CODE_SENT
        st.rerun()


def render_code_entry():
    st.header("Enter the code Telegram sent you")
    connector: TelegramConnector = st.session_state[TELETHON_CLIENT]
    code = st.text_input("Code")
    password = st.text_input("2FA password (leave blank if you don't have one)", type="password")

    if st.button("Submit"):
        try:
            done = run_async(connector.submit_code(code))
            if not done:
                if not password:
                    st.warning("This account has 2FA enabled — enter the password too.")
                    return
                run_async(connector.submit_password(password))
            st.session_state[AUTH_STAGE] = AuthStage.AUTHENTICATED
            st.rerun()
        except Exception as e:
            st.error(f"Login failed: {e}")


def ingest_group_if_needed(connector: TelegramConnector, group_id: str):
    if group_id in st.session_state[INGESTED_GROUPS]:
        return
    with st.spinner("Indexing this group's history — first time only..."):
        while True:
            batch = run_async(connector.fetch_messages(group_id, limit=200))
            if not batch:
                break
            texts, metas, ids = chunk_messages(batch)
            if texts:
                embeddings = embed_chunks(texts)
                vector_store.add_chunks(group_id, ids, texts, metas, embeddings)
    st.session_state[INGESTED_GROUPS].add(group_id)


def render_dashboard():
    st.header("Your groups")
    connector: TelegramConnector = st.session_state[TELETHON_CLIENT]

    if not st.session_state[DIALOG_LIST]:
        with st.spinner("Loading groups..."):
            st.session_state[DIALOG_LIST] = run_async(connector.list_groups())

    models = available_models()
    if not models:
        st.warning("No Ollama models detected — pull one (e.g. `ollama pull llama3.2`) "
                    "and refresh this page.")
    else:
        st.session_state[SELECTED_MODEL] = st.selectbox("Model", options=list(models.keys()))

    for group in st.session_state[DIALOG_LIST]:
        if st.button(group.group_name, key=f"group_{group.group_id}"):
            st.session_state[ACTIVE_GROUP_ID] = group.group_id
            ingest_group_if_needed(connector, group.group_id)
            st.rerun()


def render_chat_room():
    group_id = st.session_state[ACTIVE_GROUP_ID]
    group_name = next((g.group_name for g in st.session_state[DIALOG_LIST]
                        if g.group_id == group_id), group_id)
    st.header(f"Chat room — {group_name}")
    st.caption(f"group_id={group_id} | {vector_store.count(group_id)} chunks indexed "
               f"for THIS group")
    if st.button("← Back to dashboard"):
        st.session_state[ACTIVE_GROUP_ID] = None
        st.rerun()
        return

    st.session_state[CHAT_HISTORY].setdefault(group_id, [])
    for entry in st.session_state[CHAT_HISTORY][group_id]:
        role, text, sources = entry
        with st.chat_message(role):
            st.write(text)
            if sources:
                with st.expander(f"Sources retrieved ({len(sources)} chunks)"):
                    for s in sources:
                        st.caption(f"group_id={s.get('group_id')} · "
                                   f"{s.get('sender_name')} @ {s.get('timestamp')}")

    query = st.chat_input("Ask something about this group's history...")
    if query:
        st.session_state[CHAT_HISTORY][group_id].append(("user", query, None))
        sources = []
        try:
            answer, sources = answer_query(
                vector_store, group_id, query, st.session_state[SELECTED_MODEL])
        except Exception as e:
            answer = f"⚠️ Couldn't get an answer: {e}"
        st.session_state[CHAT_HISTORY][group_id].append(("assistant", answer, sources))
        st.rerun()


# --- Router: dispatches on auth stage, then on whether a group is active ---
stage = st.session_state[AUTH_STAGE]
if stage == AuthStage.GATEWAY:
    render_gateway()
elif stage == AuthStage.CODE_SENT:
    render_code_entry()
elif stage == AuthStage.AUTHENTICATED:
    if st.session_state[ACTIVE_GROUP_ID]:
        render_chat_room()
    else:
        render_dashboard()