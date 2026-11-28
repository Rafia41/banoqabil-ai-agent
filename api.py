
import csv
import json
import random
import re
import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Any, List

from banoqabil_rag import answer, retrieve, generate_stream


# ---------------- SETTINGS ----------------

BASE_DIR = Path(__file__).resolve().parent

# Serverless hosts (Functions) mein project folder read-only hota hai,
# sirf /tmp mein likha ja sakta hai. Local par pehle jaisa hi chalega.
DATA_DIR = BASE_DIR
if not os.access(BASE_DIR, os.W_OK):
    DATA_DIR = Path("/tmp")

CHAT_HISTORY_FILE = DATA_DIR / "chat_history.json"
FEEDBACK_FILE = DATA_DIR / "feedback.csv"

app = FastAPI(title="Bano Qabil Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "https://banoqabil-assistant-ui.vercel.app",
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------- REQUEST MODELS ----------------

class ChatRequest(BaseModel):
    question: str


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    rating: str
    sources: list[str] = []
    
class HistoryRequest(BaseModel):
    history: List[Any]


# ---------------- HELPERS ----------------

def load_history():

    if not CHAT_HISTORY_FILE.exists():
        return []

    try:
        with open(CHAT_HISTORY_FILE, "r", encoding="utf-8") as f:
            history = json.load(f)

        return history if isinstance(history, list) else []

    except (json.JSONDecodeError, OSError):
        return []


def save_history(history):

    with open(CHAT_HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=4)


def get_sources(contexts, limit=3):

    sources = []
    seen_urls = set()

    for context in contexts:

        url = context.get("url", "")

        if url.startswith("http") and url not in seen_urls:

            seen_urls.add(url)

            title = context.get("title", "Source")
            title = title.split(" - Bano Qabil")[0].strip()

            sources.append({
                "title": title or "Source",
                "url": url
            })

    return sources[:limit]


def sse_event(event, data):

    return (
        f"event: {event}\n"
        f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    )
    

INTRO_REPLY = (
    "I am the Bano Qabil AI Assistant. 🌟 I help you with information from "
    "the Bano Qabil website, such as:\n\n"
    "• Courses offered and their details\n"
    "• Course duration and prerequisites\n"
    "• Registration and admission process\n"
    "• Campus locations and general information\n\n"
    "Ask me anything about Bano Qabil!"
)

SALAM_REPLIES = [
    "Wa Alaikum Assalam! 🌸 Welcome to Bano Qabil. I'm your AI Assistant, "
    "and I'd love to help you today. What would you like to know?",
    "Wa Alaikum Assalam! 😊 So happy to have you here. Ask me anything "
    "about Bano Qabil courses, registration or campuses.",
]

HELLO_REPLIES = [
    "Hello! 😊 Welcome to Bano Qabil. How can I help you today?",
    "Hi there! 🌟 I'm the Bano Qabil AI Assistant. Ask me anything about "
    "courses, admissions or campuses.",
]

THANKS_REPLIES = [
    "You're most welcome! 😊 I'm always happy to help. If you have any "
    "other questions about Bano Qabil, just ask anytime.",
    "My pleasure! 🌟 Wishing you all the best on your learning journey. "
    "I'm here whenever you need me.",
    "Aww, thank you for the kind words! 💚 Feel free to ask me anything "
    "else about Bano Qabil.",
]

BYE_REPLIES = [
    "Allah Hafiz! 🌿 Take care, and best of luck with your learning journey!",
    "Goodbye! 😊 Come back anytime you have questions about Bano Qabil.",
]

INTRO_PATTERNS = [
    "who are you",
    "what are you",
    "what do you do",
    "what can you do",
    "introduce yourself",
    "tell me about yourself",
    "your name",
    "how can you help",
]

SALAM_PHRASES = {
    "salam", "aoa", "assalam o alaikum", "assalamualaikum",
    "assalam u alaikum", "assalamu alaikum", "asalam o alaikum",
}

HELLO_PHRASES = {
    "hi", "hello", "hey", "hi there", "hello there", "hey there",
    "good morning", "good afternoon", "good evening", "how are you",
}

THANKS_WORDS = [
    "thank", "shukriya", "shukria", "jazak", "appreciate",
    "well done", "great job", "good job", "awesome", "amazing",
]

BYE_WORDS = ["bye", "goodbye", "allah hafiz", "khuda hafiz", "see you"]


def get_small_talk_reply(question):

    text = re.sub(r"[^a-z0-9\s]", " ", question.lower())
    text = " ".join(text.split())
    word_count = len(text.split())

    # Short thank-you / appreciation messages (not real questions)
    if "?" not in question and word_count <= 8:

        if any(w in text for w in THANKS_WORDS):
            return random.choice(THANKS_REPLIES)

        if any(w in text for w in BYE_WORDS) and word_count <= 4:
            return random.choice(BYE_REPLIES)

    if text in SALAM_PHRASES:
        return random.choice(SALAM_REPLIES)

    if text in HELLO_PHRASES:
        return random.choice(HELLO_REPLIES)

    if any(p in text for p in INTRO_PATTERNS):
        return INTRO_REPLY

    return None


# ---------------- API ROUTES ----------------

@app.get("/")
def home():

    return {
        "status": "online",
        "message": "Bano Qabil Assistant API is running."
    }


# ---------------- NORMAL CHAT ----------------

@app.post("/chat")
def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    start_time = time.perf_counter()

    try:

        response = answer(question)

        if response.get("error"):
            raise RuntimeError(response["error"])

        ai_answer = response.get("answer", "")
        contexts = response.get("contexts", [])

        elapsed_time = time.perf_counter() - start_time

        return {
            "answer": ai_answer,
            "sources": get_sources(contexts),
            "contexts": contexts,
            "elapsed_time": round(elapsed_time, 2)
        }

    except Exception as e:

        print(f"[API ERROR] {e}")

        raise HTTPException(
            status_code=500,
            detail="Sorry, something went wrong. Please try again."
        )


# ---------------- STREAMING CHAT ----------------

@app.post("/chat/stream")
def chat_stream(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    def event_generator():

        start_time = time.perf_counter()

        try:
            small_talk = get_small_talk_reply(question)

            if small_talk:

                yield sse_event("meta", {
                    "sources": [],
                    "contexts": []
                })

                yield sse_event("token", {"content": small_talk})

                yield sse_event("done", {
                    "elapsed_time": round(
                        time.perf_counter() - start_time, 2
                    )
                })

                return

            # 1. Retrieve website context
            print("\n[API] Streaming request received.")

            contexts = retrieve(question)

            # 2. Send source metadata to frontend
            sources = get_sources(contexts)

            yield sse_event("meta", {
                "sources": sources,
                "contexts": contexts
            })

            # 3. Handle missing context
            if not contexts:

                yield sse_event("token", {
                    "content": (
                        "Sorry, I couldn't find this on Bano Qabil Website."
                    )
                })

            else:

                # 4. Stream Groq response token by token
                print("[API] Starting Groq streaming...")

                for token in generate_stream(question, contexts):

                    yield sse_event("token", {
                        "content": token
                    })

            # 5. Send completion time
            elapsed_time = time.perf_counter() - start_time

            yield sse_event("done", {
                "elapsed_time": round(elapsed_time, 2)
            })

            print(
                f"[API] Streaming completed in {elapsed_time:.2f}s"
            )

        except Exception as e:

            print(f"[STREAM ERROR] {repr(e)}")

            yield sse_event("error", {
                "message": (
                    "Sorry, something went wrong. Please try again."
                )
            })

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


# ---------------- HISTORY ----------------

@app.get("/history")
def get_history():

    return {"history": load_history()}


@app.post("/history")
def update_history(payload: HistoryRequest):

    try:
        save_history(payload.history)
        return {"success": True}

    except OSError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/history")
def clear_history():

    try:
        save_history([])
        return {"success": True}

    except OSError as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------- FEEDBACK ----------------

@app.post("/feedback")
def save_feedback(request: FeedbackRequest):

    if request.rating not in ["good", "bad"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid feedback rating."
        )

    is_new = not FEEDBACK_FILE.exists()

    try:

        with open(
            FEEDBACK_FILE,
            "a",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.writer(f)

            if is_new:
                writer.writerow([
                    "time",
                    "question",
                    "answer",
                    "rating",
                    "sources"
                ])

            writer.writerow([
                time.strftime("%Y-%m-%dT%H:%M:%S"),
                request.question,
                request.answer,
                request.rating,
                " | ".join(request.sources)
            ])

        return {"success": True}

    except OSError as e:
        raise HTTPException(status_code=500, detail=str(e))
