"""Run with: streamlit run app.py"""

import csv
import html
import json
import os
import re
import time

import streamlit as st
from banoqabil_rag import answer


# ---------------- SETTINGS ----------------

BOT_AVATAR = "🤖"
USER_AVATAR = "👤"

WELCOME = (
    "Assalam-o-Alaikum! I am the Bano Qabil AI Assistant. "
    "How can I help you today?"
)

FEEDBACK_FILE = "feedback.csv"
CHAT_HISTORY_FILE = "chat_history.json"

SUGGESTED = [
    "What courses are offered by Bano Qabil?",
    "What is the security deposit amount?",
    "How can I register for Bano Qabil?",
    "Where are the Bano Qabil campuses?",
]

SIDEBAR_SUGGESTIONS = {
    "Explore Courses": "What courses are offered by Bano Qabil?",
    "Course Duration": "What is the duration of Bano Qabil courses?",
    "Prerequisites": "What are the prerequisites for Bano Qabil courses?",
    "Campus Information": "Tell me about Bano Qabil campuses.",
    "General Information": "Tell me about Bano Qabil.",
}


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Bano Qabil Assistant",
    page_icon=BOT_AVATAR,
    layout="centered",
)


# ---------------- CHAT HISTORY STORAGE ----------------

def new_chat():
    return []


def load_chat_history():
    """Load the saved conversation from the local JSON file."""
    if not os.path.exists(CHAT_HISTORY_FILE):
        return []

    try:
        with open(CHAT_HISTORY_FILE, "r", encoding="utf-8") as f:
            history = json.load(f)

        if not isinstance(history, list):
            return []

        for msg in history:
            msg.setdefault("sources", [])
            msg.setdefault("question", None)
            msg["sources"] = [
                tuple(source)
                for source in msg.get("sources", [])
                if isinstance(source, (list, tuple)) and len(source) == 2
            ]

        return history

    except (json.JSONDecodeError, OSError, TypeError):
        return []


def save_chat_history():
    """Save the current conversation to the local JSON file."""
    try:
        with open(CHAT_HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(
                st.session_state.history,
                f,
                ensure_ascii=False,
                indent=4,
            )
    except OSError as e:
        st.warning(f"Could not save chat history: {e}")


# ---------------- HELPERS ----------------

def set_question(query):
    st.session_state.question_input = query


def clean_answer(text):
    """Remove source lines from the answer."""
    text = re.sub(
        r"\n+\s*\*\*Sources?\*\*\s*:.*$",
        "",
        text,
        flags=re.I | re.S,
    )

    text = re.sub(
        r"\s*\(?\s*Sources?:?\s*https?://\S+\)?",
        "",
        text,
        flags=re.I,
    )

    return text.strip()


def clean_title(title):
    return re.sub(
        r"\s*[-|]\s*Bano Qabil.*$",
        "",
        title or "",
    ).strip() or "Source"


def get_sources(contexts, limit=3):
    seen, out = set(), []

    for context in contexts:
        url = context.get("url", "")

        if url.startswith("http") and url not in seen:
            seen.add(url)
            out.append((clean_title(context.get("title")), url))

    return out[:limit]


def is_refusal(text):
    t = text.lower()
    return "couldn't find that" in t or "couldn’t find that" in t


def render_text(text):
    """Right-to-left layout for Urdu/Arabic script."""
    if re.search(r"[\u0600-\u06FF]", text):
        safe = html.escape(text).replace("\n", "<br>")
        st.markdown(
            f'<div dir="rtl" style="text-align:right">{safe}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(text)


# ---------------- FEEDBACK ----------------

def save_feedback(msg_id, rating):
    msg = next(
        (m for m in st.session_state.history if m["id"] == msg_id),
        None,
    )

    if not msg:
        return

    is_new = not os.path.exists(FEEDBACK_FILE)

    with open(FEEDBACK_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if is_new:
            writer.writerow(["time", "question", "answer", "rating", "sources"])

        writer.writerow([
            time.strftime("%Y-%m-%dT%H:%M:%S"),
            msg["question"],
            msg["content"],
            rating,
            " | ".join(url for _, url in msg["sources"]),
        ])


def feedback_widget(msg):
    key = f"fb_{msg['id']}"

    if hasattr(st, "feedback"):
        def on_change():
            value = st.session_state.get(key)

            if value is not None:
                save_feedback(
                    msg["id"],
                    "good" if value == 1 else "bad",
                )

        st.feedback("thumbs", key=key, on_change=on_change)

    else:
        col1, col2, _ = st.columns([1, 1, 8])

        col1.button(
            "👍",
            key=f"up_{msg['id']}",
            on_click=save_feedback,
            args=(msg["id"], "good"),
        )

        col2.button(
            "👎",
            key=f"down_{msg['id']}",
            on_click=save_feedback,
            args=(msg["id"], "bad"),
        )


# ---------------- SESSION STATE ----------------

if "history" not in st.session_state:
    st.session_state.history = load_chat_history()

if "next_id" not in st.session_state:
    existing_ids = [
        msg["id"]
        for msg in st.session_state.history
        if isinstance(msg.get("id"), int)
    ]
    st.session_state.next_id = max(existing_ids, default=0) + 1

if "last_contexts" not in st.session_state:
    st.session_state.last_contexts = []

if "last_elapsed_time" not in st.session_state:
    st.session_state.last_elapsed_time = 0


# ---------------- DARK PROFESSIONAL CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

:root {
    --bg: #0B1412;
    --panel: #14231F;
    --panel-soft: #192D26;
    --green: #16A078;
    --green-dark: #116B50;
    --text: #E5EFEB;
    --muted: #91AA9D;
    --border: rgba(105, 180, 145, 0.18);
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse at 8% 4%, rgba(22,160,120,0.12), transparent 34%),
        radial-gradient(ellipse at 92% 88%, rgba(16,75,54,0.16), transparent 38%),
        var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif !important;
}

.stApp *, [data-testid="stSidebar"] * {
    font-family: 'Inter', sans-serif !important;
}

[data-testid="stHeader"], [data-testid="stToolbar"] {
    background: rgba(11,20,18,0.88) !important;
    box-shadow: none !important;
}

.block-container {
    max-width: 850px;
    padding-top: 3.2rem;
    padding-bottom: 1.2rem;
}

/* Header */
.header {
    position: relative;
    overflow: hidden;
    background: linear-gradient(120deg, #102B23, #145C42, #087E65, #102B23);
    background-size: 300% 300%;
    animation: gradientMove 10s ease infinite;
    border: 1px solid rgba(94,205,158,0.24);
    padding: 22px 24px;
    border-radius: 18px;
    color: white;
    margin-bottom: 18px;
    text-align: center;
    box-shadow: 0 10px 32px rgba(0,0,0,0.28);
}

.header h1 {
    color: #FFFFFF !important;
    font-size: 25px;
    font-weight: 750;
    letter-spacing: -0.5px;
    margin: 0;
}

.header p {
    color: #D0E9DD !important;
    font-size: 12px;
    margin: 5px 0 0;
}

@keyframes gradientMove {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* Welcome glass card */
.welcome-message {
    display: flex;
    align-items: center;
    gap: 14px;
    background: rgba(24,43,36,0.78);
    border: 1px solid var(--border);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    padding: 16px 20px;
    border-radius: 15px;
    margin: 15px 0;
    width: 100%;
    box-sizing: border-box;
    box-shadow: 0 8px 25px rgba(0,0,0,0.15);
    animation: fadeUp 0.55s ease both;
}

.welcome-avatar {
    width: 43px;
    height: 43px;
    min-width: 43px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 23px;
    background: rgba(22,160,120,0.16);
    border: 1px solid rgba(94,205,158,0.22);
    border-radius: 13px;
}

.welcome-text {
    font-size: 14px;
    line-height: 1.7;
    color: #E2EEE8;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: rgba(24,43,36,0.88) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 15px;
    margin-bottom: 12px;
    color: var(--text) !important;
    box-shadow: 0 6px 20px rgba(0,0,0,0.14);
    backdrop-filter: blur(12px);
    animation: fadeUp 0.4s ease both;
}

[data-testid="stChatMessage"]:has(.msg-user) {
    background: rgba(18,48,39,0.90) !important;
    border: 1px solid rgba(22,160,120,0.30) !important;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] span {
    color: #E5EFEB;
}

.msg-user, .msg-assistant {
    display: none !important;
}

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(9px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101E19, #0C1713) !important;
    border-right: 1px solid rgba(105,180,145,0.13);
}

[data-testid="stSidebar"] > div:first-child {
    background: transparent !important;
}

.brand-title {
    color: #E7F5ED !important;
    font-size: 23px;
    font-weight: 750;
    letter-spacing: -0.5px;
}

.brand-subtitle {
    color: #9BB5A8 !important;
    font-size: 12px;
    margin-top: 2px;
    line-height: 1.6;
}

.brand-icon {
    font-size: 35px;
    margin-bottom: 3px;
}

.brand-tag {
    display: inline-block;
    background: rgba(22,160,120,0.16);
    color: #65D6A8 !important;
    border: 1px solid rgba(94,205,158,0.18);
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1px;
    padding: 6px 10px;
    border-radius: 20px;
    margin-top: 12px;
}

/* Buttons */
.stButton button, .stFormSubmitButton button {
    background: linear-gradient(135deg, #167653, #119875) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(94,205,158,0.20) !important;
    border-radius: 11px !important;
    font-weight: 600 !important;
    transition: all 0.23s ease !important;
}

.stButton button:hover, .stFormSubmitButton button:hover {
    background: linear-gradient(135deg, #16875F, #16A078) !important;
    transform: translateY(-2px);
    box-shadow: 0 5px 18px rgba(22,160,120,0.22);
}

[data-testid="stSidebar"] div[data-testid="stButton"] button {
    background: rgba(27,53,43,0.82) !important;
    color: #DDEDE4 !important;
    border: 1px solid rgba(105,180,145,0.17) !important;
    text-align: left !important;
}

[data-testid="stSidebar"] div[data-testid="stButton"] button:hover {
    background: #17694D !important;
    border-color: #36B889 !important;
    transform: translateX(3px);
}

/* Input */
[data-testid="stTextInput"] input {
    background: rgba(20,37,31,0.96) !important;
    color: #F0F7F3 !important;
    border: 1px solid rgba(105,180,145,0.28) !important;
    border-radius: 12px !important;
}

[data-testid="stTextInput"] input:focus {
    border-color: #16A078 !important;
    box-shadow: 0 0 0 2px rgba(22,160,120,0.15) !important;
}

[data-testid="stTextInput"] input::placeholder {
    color: #829B8E !important;
}

/* Expanders */
[data-testid="stExpander"] {
    background: rgba(20,37,31,0.88) !important;
    border: 1px solid rgba(105,180,145,0.18) !important;
    border-radius: 13px !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #DCEAE3 !important;
}

/* Loading animation */
.loader-container {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 42px 15px;
    text-align: center;
    background: rgba(20,37,31,0.90);
    border: 1px solid rgba(105,180,145,0.20);
    border-radius: 16px;
    margin: 15px 0;
    backdrop-filter: blur(12px);
}

.loader-circle {
    width: 52px;
    height: 52px;
    border: 4px solid rgba(94,205,158,0.15);
    border-top: 4px solid #16A078;
    border-radius: 50%;
    animation: spin 0.9s linear infinite;
    margin-bottom: 17px;
}

@keyframes spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

.loader-title {
    color: #DDF1E6;
    font-size: 15px;
    font-weight: 650;
}

.loader-subtitle {
    color: #9BB5A8;
    font-size: 12px;
    margin-top: 5px;
}

/* Form send button */
.stFormSubmitButton button {
    height: 40px;
    font-size: 13px !important;
}

/* General text and captions */
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2,
.stApp h3, .stMarkdown, .stCaption {
    color: #DCEAE3;
}

[data-testid="stCaptionContainer"] {
    color: #91AA9D !important;
}

hr {
    border-color: rgba(105,180,145,0.16) !important;
}

/* Footer */
#MainMenu, footer {
    visibility: hidden;
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        transition-duration: 0.01ms !important;
    }
}
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.markdown(f"""
<div class="header">
    <h1>{BOT_AVATAR} Bano Qabil Assistant</h1>
    <p>Your Learning Companion | Ask Anything About Bano Qabil</p>
</div>
""", unsafe_allow_html=True)


# ---------------- WELCOME MESSAGE ----------------

st.markdown(f"""
<div class="welcome-message">
    <div class="welcome-avatar">{BOT_AVATAR}</div>
    <div class="welcome-text">{WELCOME}</div>
</div>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="brand-icon">🎓</div>
        <div class="brand-title">Qabil Star Hub</div>
        <div class="brand-subtitle">Your Learning Journey Starts Here</div>
        <div class="brand-tag">STUDENT SUPPORT</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown("### What can I help you with?")

    for label, query in SIDEBAR_SUGGESTIONS.items():
        st.button(
            label,
            use_container_width=True,
            on_click=set_question,
            args=(query,),
        )

    st.divider()

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.history = new_chat()
        save_chat_history()
        st.session_state.last_contexts = []
        st.session_state.last_elapsed_time = 0
        st.session_state.pop("last_error", None)
        st.rerun()

    st.caption("Powered by RAG + Pinecone + Groq")


# ---------------- DISPLAY CHAT HISTORY ----------------

for msg in st.session_state.history:
    role = msg["role"]

    with st.chat_message(
        role,
        avatar=USER_AVATAR if role == "user" else BOT_AVATAR,
    ):
        st.markdown(
            f'<span class="msg-{role}"></span>',
            unsafe_allow_html=True,
        )

        if role == "assistant" and is_refusal(msg["content"]):
            st.warning(msg["content"], icon=":material/search:")
        else:
            render_text(msg["content"])

        if msg.get("sources"):
            st.caption(
                "Sources: "
                + " · ".join(f"[{title}]({url})" for title, url in msg["sources"])
            )

        if role == "assistant" and msg.get("question"):
            feedback_widget(msg)


# ---------------- SUGGESTED QUESTIONS ----------------

if len(st.session_state.history) == 0:
    st.markdown("**Try asking:**")
    cols = st.columns(2)

    for i, query in enumerate(SUGGESTED):
        cols[i % 2].button(
            query,
            key=f"sugg_{i}",
            use_container_width=True,
            on_click=set_question,
            args=(query,),
        )


# ---------------- USER INPUT ----------------

with st.form("chat_form", clear_on_submit=True):
    col1, col2 = st.columns([8, 2])

    with col1:
        question = st.text_input(
            "Ask your question",
            placeholder="Ask about Bano Qabil...",
            label_visibility="collapsed",
            key="question_input",
        )

    with col2:
        submitted = st.form_submit_button(
            "Send",
            icon=":material/send:",
            help="Send message",
            use_container_width=True,
        )


# ---------------- PROCESS USER QUESTION ----------------

run_q = question.strip() if submitted and question.strip() else None

if run_q:
    uid = st.session_state.next_id
    st.session_state.next_id += 2

    st.session_state.history.append({
        "id": uid,
        "role": "user",
        "content": run_q,
        "sources": [],
        "question": None,
    })

    save_chat_history()

    start_time = time.perf_counter()
    loading_area = st.empty()

    try:
        with loading_area:
            st.markdown("""
            <div class="loader-container">
                <div class="loader-circle"></div>
                <div class="loader-title">Preparing Your Answer...</div>
                <div class="loader-subtitle">
                    Searching Bano Qabil information. Please wait!
                </div>
            </div>
            """, unsafe_allow_html=True)

        response = answer(run_q)

        if response.get("error"):
            raise RuntimeError(response["error"])

        ai_answer = clean_answer(response["answer"]) or response["answer"]
        contexts = response["contexts"]
        elapsed_time = time.perf_counter() - start_time

        st.session_state.history.append({
            "id": uid + 1,
            "role": "assistant",
            "content": ai_answer,
            "sources": (
                [] if is_refusal(ai_answer)
                else get_sources(contexts)
            ),
            "question": run_q,
        })

        st.session_state.last_contexts = contexts
        st.session_state.last_elapsed_time = elapsed_time
        st.session_state.pop("last_error", None)

    except Exception as e:
        elapsed_time = time.perf_counter() - start_time

        st.session_state.history.append({
            "id": uid + 1,
            "role": "assistant",
            "content": "Sorry, something went wrong. Please try again.",
            "sources": [],
            "question": None,
        })

        st.session_state.last_contexts = []
        st.session_state.last_elapsed_time = elapsed_time
        st.session_state.last_error = str(e)

    finally:
        save_chat_history()
        loading_area.empty()

    st.rerun()


# ---------------- LAST RESPONSE DETAILS ----------------

if st.session_state.last_elapsed_time > 0:
    st.caption(
        f"⏱ Response generated in "
        f"{st.session_state.last_elapsed_time:.2f} seconds"
    )

contexts = st.session_state.last_contexts

if contexts:
    with st.expander("View Retrieved Sources"):
        for i, item in enumerate(contexts, start=1):
            st.markdown(f"**{i}. {item.get('title', 'Source')}**")

            st.caption(
                f"Similarity Score: {item.get('score', 0):.3f}"
            )

            if item.get("url", "").startswith("http"):
                st.markdown(f"[Open Source]({item['url']})")

            if i < len(contexts):
                st.divider()


# ---------------- ERRORS ----------------

if "last_error" in st.session_state:
    st.error(st.session_state.pop("last_error"))


# ---------------- FOOTER ----------------

st.markdown("""
<div style="
    text-align: center;
    color: #829B8E;
    font-family: 'Inter', sans-serif;
    font-size: 10px;
    padding-top: 10px;
    padding-bottom: 5px;
">
    Bano Qabil Assistant | Powered by Rafia Najam
</div>
""", unsafe_allow_html=True)
