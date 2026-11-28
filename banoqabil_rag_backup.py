
"""
Bano Qabil Hybrid RAG Backend for Streamlit

LLM         : Groq - openai/gpt-oss-20b
Vector DB   : Pinecone Hybrid Index
Dense       : MiniLM all-MiniLM-L6-v2
Sparse      : BM25Encoder
Reranker    : Multilingual Cross-Encoder

Import:
    from banoqabil_rag import answer
"""

import os
import time
import pickle

from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_openai import ChatOpenAI


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

load_dotenv(os.path.join(BASE_DIR, ".env"))

PINECONE_INDEX_NAME = os.getenv(
    "PINECONE_INDEX_HYBRID",
    "banoqabil-hybrid-index"
)

PINECONE_NAMESPACE = "banoqabil"

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

RERANKER_MODEL_NAME = (
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)

BM25_FILE = os.path.join(
    BASE_DIR,
    "bm25_encoder.pkl"
)

LLM_MODEL = "openai/gpt-oss-20b"
LLM_BASE_URL = "https://api.groq.com/openai/v1"

CANDIDATE_TOP_K = 15
TOP_K = 5

DENSE_DIMENSION = 384

DEBUG_RAG = False


print("LOADED RAG FILE:", os.path.abspath(__file__))
print("PINECONE INDEX:", PINECONE_INDEX_NAME)
print("NAMESPACE:", PINECONE_NAMESPACE)


# ---------------------------------------------------------
# SYSTEM PROMPT
# ---------------------------------------------------------

SYSTEM_PROMPT = """
You are the official Bano Qabil website assistant.

Answer the user's question using ONLY the provided Bano Qabil
website context.

IMPORTANT RULES:

1. Reply in the same language as the user's question.
2. If the question is in Roman Urdu, reply in Roman Urdu.
3. Give clear, useful and sufficiently detailed answers.
4. If the user asks for all available courses, list all courses
   supported by the provided context.
5. For a specific course, include available details such as:
   - Course name
   - Duration
   - Weekly hours
   - Prerequisites
   - Course description
   - Learning outcomes
6. For registration questions, explain the steps in order
   when that information is available.
7. Never invent course details, dates, fees, deadlines,
   phone numbers, email addresses or locations.
8. If information is missing, clearly say so.
9. Do not use outside knowledge to fill missing information.
10. Avoid repeating the same information.
11. Do not mention Pinecone, embeddings, BM25, retrieval,
    reranking or internal technical processes.
12. Do not start with a greeting unless the user only sends
    a greeting.
13. Include only the most relevant source URL at the end
    when available.
14. Do not call the user Qabil Star in every answer.

Your goal is to provide accurate and helpful information
about Bano Qabil.
"""


# ---------------------------------------------------------
# GLOBAL CONNECTIONS
# ---------------------------------------------------------

_pc = None
_index = None

_embedding_model = None
_bm25_encoder = None
_reranker = None
_llm = None


# ---------------------------------------------------------
# PINECONE CONNECTION
# ---------------------------------------------------------

def get_index():

    global _pc, _index

    if _index is None:

        api_key = os.getenv("PINECONE_API_KEY")

        if not api_key:
            raise ValueError(
                "PINECONE_API_KEY missing from .env file."
            )

        _pc = Pinecone(api_key=api_key)

        description = _pc.describe_index(
            PINECONE_INDEX_NAME
        )

        if description.dimension != DENSE_DIMENSION:
            raise ValueError(
                f"Expected dimension {DENSE_DIMENSION}, "
                f"got {description.dimension}."
            )

        if description.metric != "dotproduct":
            raise ValueError(
                "Hybrid index must use dotproduct metric."
            )

        _index = _pc.Index(PINECONE_INDEX_NAME)

        print("[RAG] Connected to Hybrid Pinecone index.")

    return _index


# ---------------------------------------------------------
# DENSE EMBEDDING MODEL
# ---------------------------------------------------------

def get_embeddings():

    global _embedding_model

    if _embedding_model is None:

        print("[RAG] Loading MiniLM model...")

        _embedding_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME
        )

        dimension = (
            _embedding_model.get_embedding_dimension()
        )

        if dimension != DENSE_DIMENSION:
            raise ValueError(
                f"Expected dimension {DENSE_DIMENSION}, "
                f"got {dimension}."
            )

        print("[RAG] MiniLM loaded successfully.")

    return _embedding_model


# ---------------------------------------------------------
# BM25 SPARSE ENCODER
# ---------------------------------------------------------

def get_bm25_encoder():

    global _bm25_encoder

    if _bm25_encoder is None:

        if not os.path.exists(BM25_FILE):
            raise FileNotFoundError(
                f"BM25 encoder not found: {BM25_FILE}"
            )

        print("[RAG] Loading BM25 encoder...")

        with open(BM25_FILE, "rb") as file:

            _bm25_encoder = pickle.load(file)

        print("[RAG] BM25 encoder loaded successfully.")

    return _bm25_encoder


# ---------------------------------------------------------
# CROSS-ENCODER RERANKER
# ---------------------------------------------------------

def get_reranker():

    global _reranker

    if _reranker is None:

        print("[RAG] Loading multilingual reranker...")

        _reranker = CrossEncoder(
            RERANKER_MODEL_NAME
        )

        print("[RAG] Reranker loaded successfully.")

    return _reranker


# ---------------------------------------------------------
# GROQ LLM
# ---------------------------------------------------------

def get_llm():

    global _llm

    if _llm is None:

        groq_key = (
            os.getenv("GROQ_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )

        if not groq_key:
            raise ValueError(
                "GROQ_API_KEY missing from .env file."
            )

        _llm = ChatOpenAI(
            api_key=groq_key,
            model=LLM_MODEL,
            base_url=LLM_BASE_URL,
            temperature=0,
            max_tokens=2000
        )

        print("[RAG] Groq initialized successfully.")

    return _llm


# ---------------------------------------------------------
# HYBRID RETRIEVAL
# ---------------------------------------------------------


def retrieve(query, k=TOP_K):

    index = get_index()
    dense_model = get_embeddings()
    bm25_encoder = get_bm25_encoder()

    clean_query = query.strip()
    query_lower = clean_query.lower()

    # Detect broad course catalogue questions
    catalogue_phrases = [
        "all courses",
        "list courses",
        "list of courses",
        "course names",
        "courses offered",
        "courses does",
        "what courses",
        "which courses",
        "courses can i",
        "available courses",
        "course catalogue",
        "course catalog",
        "it courses",
        "enroll in"
    ]

    is_catalogue_query = (
        "course" in query_lower
        or "courses" in query_lower
    ) and any(
        phrase in query_lower
        for phrase in catalogue_phrases
    )

    # Generate dense query embedding
    dense_vector = dense_model.encode(
        clean_query,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).tolist()

    # Generate sparse BM25 query vector
    sparse_result = bm25_encoder.encode_queries(
        [clean_query]
    )[0]

    sparse_vector = {
        "indices": sparse_result["indices"],
        "values": sparse_result["values"]
    }

    candidates = []
    seen_texts = set()

    def add_candidates(matches):

        for match in matches:

            metadata = match.metadata or {}

            text = metadata.get("text", "").strip()
            title = metadata.get("title", "").strip()
            url = metadata.get("url", "").strip()

            if not text:
                continue

            normalized_text = " ".join(
                text.lower().split()
            )

            if normalized_text in seen_texts:
                continue

            seen_texts.add(normalized_text)

            candidates.append({
                "id": match.id,
                "score": float(match.score or 0),
                "text": text,
                "title": title,
                "url": url
            })

    # -----------------------------------------------------
    # NORMAL HYBRID RETRIEVAL
    # -----------------------------------------------------

    response = index.query(
        vector=dense_vector,
        sparse_vector=sparse_vector,
        top_k=CANDIDATE_TOP_K,
        namespace=PINECONE_NAMESPACE,
        include_metadata=True
    )

    add_candidates(response.matches)

    # -----------------------------------------------------
    # TARGETED COURSE CATALOGUE RETRIEVAL
    # -----------------------------------------------------

    if is_catalogue_query:

        if DEBUG_RAG:
            print("[RAG] Course catalogue query detected.")

        course_response = index.query(
            vector=dense_vector,
            sparse_vector=sparse_vector,
            top_k=30,
            namespace=PINECONE_NAMESPACE,
            include_metadata=True,
            filter={
                "url": {
                    "$eq": "https://banoqabil.pk/courses"
                }
            }
        )

        add_candidates(course_response.matches)

        if DEBUG_RAG:
            print(
                "[RAG] Course listing chunks retrieved:",
                len([
                    item for item in candidates
                    if item["url"] == "https://banoqabil.pk/courses"
                ])
            )

    if not candidates:
        return []

    # -----------------------------------------------------
    # CROSS-ENCODER RERANKING
    # -----------------------------------------------------

    reranker = get_reranker()

    pairs = [
        [clean_query, item["text"]]
        for item in candidates
    ]

    rerank_scores = reranker.predict(
        pairs,
        show_progress_bar=False
    )

    for item, score in zip(candidates, rerank_scores):
        item["rerank_score"] = float(score)

    candidates.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    # -----------------------------------------------------
    # FINAL RESULT SELECTION
    # -----------------------------------------------------

    if is_catalogue_query:

        # Keep the best course listing chunks
        listing_chunks = [
            item for item in candidates
            if item["url"] == "https://banoqabil.pk/courses"
        ]

        # Keep individual course pages as supporting details
        individual_courses = [
            item for item in candidates
            if "/courses/" in item["url"]
            and item["url"] != "https://banoqabil.pk/courses"
        ]

        # Listing page contains the overall catalogue.
        # Individual pages provide additional course details.
        final_results = (
            listing_chunks[:10]
            + individual_courses[:5]
        )

    else:

        final_results = candidates[:k]

    if DEBUG_RAG:

        print("\n[RAG] Final retrieved results:")

        for item in final_results:

            print(
                item["title"],
                "|",
                item["url"],
                "| Rerank:",
                round(item["rerank_score"], 4)
            )

    return final_results


# ---------------------------------------------------------
# FORMAT RETRIEVED CONTEXT
# ---------------------------------------------------------

def format_context(contexts):

    formatted_context = []

    for i, item in enumerate(contexts, 1):

        title = item.get("title", "Bano Qabil")
        url = item.get("url", "")
        text = item.get("text", "")

        formatted_context.append(
            f"""
SOURCE {i}
TITLE: {title}
URL: {url}

CONTENT:
{text}
"""
        )

    return "\n\n".join(formatted_context)


# ---------------------------------------------------------
# GENERATE ANSWER USING GROQ
# ---------------------------------------------------------

def generate(query, contexts):

    llm = get_llm()

    context_text = format_context(contexts)

    user_prompt = f"""
BANO QABIL WEBSITE CONTEXT:

{context_text}

USER QUESTION:
{query}

Answer the user's question using only the context above.

If the user asks for all courses, carefully collect the
course names from all relevant context chunks.

Do not omit course names that are clearly present.

If a detail is not available in the context, say so.
"""

    response = llm.invoke([
        ("system", SYSTEM_PROMPT),
        ("human", user_prompt)
    ])

    return response.content


# ---------------------------------------------------------
# MAIN ANSWER FUNCTION - STREAMLIT USES THIS
# ---------------------------------------------------------


def answer(query, k=TOP_K):

    total_start = time.perf_counter()

    try:
        # Measure retrieval time
        retrieval_start = time.perf_counter()

        contexts = retrieve(query, k=k)

        retrieval_time = time.perf_counter() - retrieval_start

        print(f"\n[TIMING] Retrieval: {retrieval_time:.2f} seconds")

        if not contexts:
            print("[RAG] No relevant contexts found.")

            return {
                "answer": (
                    "Sorry, mujhe Bano Qabil website par "
                    "is sawal se related information nahi mili."
                ),
                "contexts": []
            }

        print("[RAG] Retrieved contexts:", len(contexts))

        # Measure Groq generation time
        generation_start = time.perf_counter()

        generated_answer = generate(query, contexts)

        generation_time = time.perf_counter() - generation_start

        print(f"[TIMING] Groq Generation: {generation_time:.2f} seconds")

        total_time = time.perf_counter() - total_start

        print("\n" + "=" * 45)
        print(f"[TIMING] Retrieval:   {retrieval_time:.2f}s")
        print(f"[TIMING] Generation:  {generation_time:.2f}s")
        print(f"[TIMING] Total:       {total_time:.2f}s")
        print("=" * 45)

        print("\n[RAG] Generated Answer:")
        print(generated_answer)

        return {
            "answer": generated_answer,
            "contexts": contexts
        }

    except Exception as e:

        print("[RAG ERROR]", str(e))

        return {
            "answer": (
                "Maazrat, jawab generate karte waqt "
                "technical issue aa gaya hai. Dobara "
                "koshish karein."
            ),
            "contexts": []
        }


# ---------------------------------------------------------
# COMMAND LINE TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    print("\nBano Qabil Hybrid RAG Assistant\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit", "bye"]:
            print("Bot: Allah Hafiz!")
            break

        if not question:
            continue

        result = answer(question)

        print("\nBot:", result["answer"])
        print("\n" + "-" * 60 + "\n")


