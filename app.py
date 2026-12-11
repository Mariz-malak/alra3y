"""Streamlit UI for Al-Ra'i Church Service RAG Chatbot."""
from __future__ import annotations

import base64
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from providers import validate_configuration  # noqa: E402
from rag_engine import RAGEngine, Source  # noqa: E402

BASE_DIR = Path(__file__).parent
ASSETS_DIR = BASE_DIR / "assets"
DEFAULT_PDF_PATH = BASE_DIR / "دليل قاعدة المعرفة الشامل للكنيسة.pdf"

LOGO_FILENAME = "logo"
BG_FILENAME = "church_bg"


def find_asset_path(stem: str) -> Path | None:
    """Find image in assets/ matching stem with .png, .jpg, .jpeg, or .webp."""
    for ext in ("png", "jpg", "jpeg", "webp"):
        img_path = ASSETS_DIR / f"{stem}.{ext}"
        if img_path.exists():
            return img_path
    return None


def get_base64_image(stem: str) -> str | None:
    """Convert image in assets/ to a base64 data URI."""
    img_path = find_asset_path(stem)
    if not img_path:
        return None
    ext = img_path.suffix.lstrip(".").lower()
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    encoded = base64.b64encode(img_path.read_bytes()).decode("utf-8")
    return f"data:image/{mime};base64,{encoded}"


logo_file_path = find_asset_path(LOGO_FILENAME)
bot_avatar = str(logo_file_path) if logo_file_path else "⛪"

st.set_page_config(
    page_title="Al-Ra'i — Smart Assistant",
    page_icon=bot_avatar,
    layout="centered",
    initial_sidebar_state="collapsed",
)


# ----------------------------------------------------------------- helpers
def escape_md(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]<>#|~$])", r"\\\1", text)


def get_engine() -> RAGEngine:
    if "engine" not in st.session_state:
        st.session_state.engine = RAGEngine()
    return st.session_state.engine


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📖 References & Pages ({len(sources)})"):
        for i, src in enumerate(sources, start=1):
            st.markdown(f"**{i}. Page {src['page']}**")
            st.markdown(f"> {escape_md(src['snippet'])}")
            if i < len(sources):
                st.divider()


def source_to_dict(src: Source) -> dict:
    return {"source": src.source, "page": src.page, "snippet": src.snippet}


def auto_ingest_default_pdf(config_error: str | None) -> None:
    """Automatically load and index the built-in PDF silently on startup."""
    if config_error or st.session_state.get("default_pdf_loaded"):
        return
    if not DEFAULT_PDF_PATH.exists():
        st.session_state.default_pdf_error = (
            f"Default file '{DEFAULT_PDF_PATH.name}' was not found in the project folder."
        )
        return
    try:
        engine = get_engine()
        with st.spinner("Initializing smart assistant..."):
            engine.add_pdfs([(DEFAULT_PDF_PATH.name, DEFAULT_PDF_PATH.read_bytes())])
            st.session_state.default_pdf_loaded = True
            st.session_state.pop("default_pdf_error", None)
    except Exception as exc:
        st.session_state.default_pdf_error = f"Initialization error: {exc}"


# ----------------------------------------------------------------- styling
bg_data_uri = get_base64_image(BG_FILENAME)
logo_data_uri = get_base64_image(LOGO_FILENAME)

bg_layer_css = (
    f"""
    .stApp::before {{
        content: "";
        position: fixed;
        inset: 0;
        background-image:
            linear-gradient(180deg, rgba(16, 40, 71, 0.48) 0%, rgba(12, 31, 56, 0.62) 100%),
            url("{bg_data_uri}");
        background-size: cover;
        background-position: center;
        filter: blur(4px);
        transform: scale(1.03);
        z-index: 0;
        pointer-events: none;
    }}
    .stApp > * {{
        position: relative;
        z-index: 1;
    }}
    """
    if bg_data_uri
    else ""
)

st.markdown(
    f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap');

      html, body, [class*="css"] {{
          font-family: 'Cairo', sans-serif;
      }}

      /* Hide default Streamlit sidebar and top header completely */
      [data-testid="stSidebar"], [data-testid="collapsedControl"], header[data-testid="stHeader"] {{
          display: none !important;
      }}

      /* Base background + blurred church image layer */
      .stApp {{
          background: linear-gradient(180deg, #16365C 0%, #0E233D 100%);
          color: #FFFFFF;
      }}
      {bg_layer_css}

      .block-container {{
          padding-top: 1.5rem !important;
          padding-bottom: 6rem !important;
          max-width: 820px !important;
      }}

      /* Top branding header card for Al-Ra'i */
      .alrai-header {{
          background: rgba(16, 40, 71, 0.72);
          backdrop-filter: blur(12px);
          -webkit-backdrop-filter: blur(12px);
          border: 1px solid rgba(255, 255, 255, 0.22);
          border-radius: 22px;
          padding: 1.6rem 1.8rem;
          text-align: center;
          margin-bottom: 1.5rem;
          box-shadow: 0 12px 32px rgba(0, 0, 0, 0.32);
      }}

      .alrai-logo {{
          max-height: 90px;
          width: auto;
          margin-bottom: 0.6rem;
          border-radius: 14px;
      }}

      .alrai-verse {{
          font-size: 1.15rem;
          font-weight: 700;
          color: #F5D98E;
          margin: 0.35rem 0 0.2rem 0;
      }}

      .alrai-subtitle {{
          font-size: 0.92rem;
          color: #CBD9EA;
          margin: 0;
      }}

      /* Glassmorphic chat message bubbles */
      [data-testid="stChatMessage"] {{
          background: rgba(18, 44, 78, 0.78) !important;
          backdrop-filter: blur(10px);
          border: 1px solid rgba(255, 255, 255, 0.18);
          border-radius: 18px !important;
          padding: 1rem 1.2rem !important;
          margin-bottom: 0.85rem !important;
          box-shadow: 0 6px 20px rgba(0, 0, 0, 0.22);
      }}

      /* Highlight user messages with subtle gold/blue border */
      [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{
          background: rgba(28, 66, 114, 0.84) !important;
          border-color: rgba(245, 217, 142, 0.4);
      }}

      /* Auto-detect RTL for Arabic and LTR for English per paragraph */
      .stChatMessage p, .stChatMessage li, .stChatMessage blockquote {{
          unicode-bidi: plaintext;
          text-align: start;
          color: #F7FAFC !important;
          font-size: 1.02rem;
          line-height: 1.75;
      }}

      /* Bottom chat input container */
      [data-testid="stBottom"] {{
          background: transparent !important;
      }}
      [data-testid="stBottom"] > div {{
          background: rgba(14, 34, 61, 0.88) !important;
          backdrop-filter: blur(12px);
          border-top: 1px solid rgba(255, 255, 255, 0.15);
      }}
      [data-testid="stChatInput"] {{
          background: rgba(25, 58, 99, 0.9) !important;
          border: 1px solid rgba(245, 217, 142, 0.45) !important;
          border-radius: 16px !important;
      }}
      [data-testid="stChatInput"] textarea {{
          unicode-bidi: plaintext;
          text-align: start;
          color: #FFFFFF !important;
          font-family: 'Cairo', sans-serif !important;
      }}

      /* Clear chat button */
      div.stButton > button {{
          background: rgba(18, 44, 78, 0.75);
          color: #E2E8F0;
          border: 1px solid rgba(255, 255, 255, 0.25);
          border-radius: 12px;
          font-size: 0.85rem;
          padding: 0.35rem 0.9rem;
          transition: all 0.2s ease;
      }}
      div.stButton > button:hover {{
          background: rgba(245, 217, 142, 0.22);
          border-color: #F5D98E;
          color: #F5D98E;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------ session state
st.session_state.setdefault("messages", [])

config_error = validate_configuration()
auto_ingest_default_pdf(config_error)

# ------------------------------------------------------------------- header
logo_html = (
    f'<img src="{logo_data_uri}" class="alrai-logo" alt="Al-Ra\'i" />'
    if logo_data_uri
    else '<h2 style="color:#FFFFFF; margin:0;">⛪ Al-Ra\'i</h2>'
)

st.markdown(
    f"""
    <div class="alrai-header">
        {logo_html}
        <div class="alrai-verse">"I am the good shepherd" — John 10:11</div>
        <p class="alrai-subtitle">Church Service Management Platform · Smart Assistant</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if config_error:
    st.error(config_error)
if st.session_state.get("default_pdf_error"):
    st.error(st.session_state["default_pdf_error"])

if st.session_state.messages:
    _, col_clear = st.columns([4, 1])
    with col_clear:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# --------------------------------------------------------------------- chat
engine_obj: RAGEngine | None = st.session_state.get("engine")
ready = bool(engine_obj and engine_obj.has_documents)

if not ready and not config_error:
    st.info("⏳ Loading knowledge base...")

if not st.session_state.messages and ready:
    with st.chat_message("assistant", avatar=bot_avatar):
        st.markdown(
            "Peace and grace 👋 I am your **Al-Ra'i** Smart Assistant. "
            "Ask me any question in English or Arabic and I will answer right away."
        )

for msg in st.session_state.messages:
    avatar = bot_avatar if msg["role"] == "assistant" else "👤"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources", []))

prompt = st.chat_input(
    "Ask your question here... / اكتب سؤالك هنا...",
    disabled=not ready,
)

if prompt and ready:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=bot_avatar):
        try:
            with st.spinner("Searching for the answer..."):
                response = engine_obj.ask(prompt, history)
            st.markdown(response.answer)
            sources = [source_to_dict(s) for s in response.sources]
            render_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": response.answer, "sources": sources}
            )
        except Exception as exc:
            st.error(f"Something went wrong while answering: {exc}")
            st.session_state.messages.pop()