
import csv
import json
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from banoqabil_rag import answer, retrieve, generate_stream


# ---------------- SETTINGS ----------------

BASE_DIR = Path(__file__).resolve().parent

CHAT_HISTORY_FILE = BASE_DIR / "chat_history.json"
FEEDBACK_FILE = BASE_DIR / "feedback.csv"

app = FastAPI(title="Bano Qabil Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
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
def update_history(history: list):

    try:
        save_history(history)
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
