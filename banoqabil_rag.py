
"""
Bano Qabil Hybrid RAG Backend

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
from concurrent.futures import ThreadPoolExecutor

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

BM25_FILE = os.path.join(BASE_DIR, "bm25_encoder.pkl")

LLM_MODEL = "openai/gpt-oss-20b"
LLM_BASE_URL = "https://api.groq.com/openai/v1"

CANDIDATE_TOP_K = 15
CATALOGUE_TOP_K = 30
TOP_K = 5

DENSE_DIMENSION = 384

DEBUG_RAG = True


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

1. Follow the RESPONSE LANGUAGE specified in the user's prompt.
2. Never change the specified response language.
3. Give clear, useful and sufficiently detailed answers.
4. If the user asks for all available courses, list all course
   names supported by the provided context.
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
11. Do not mention internal technical processes.
12. Do not start with a greeting unless the user only sends
    a greeting.
13. Include only the most relevant source URL at the end
    when available.
14. If the user greets or thanks you, reply warmly and naturally.
If the user greets you, thanks you, or appreciates you, reply in a warm,
sweet and friendly tone in 1-2 short sentences (you may use one emoji).
Do not mention sources, do not cite any URL, and do not add information
from the website. Greet back with "Wa Alaikum Assalam" if they say
"Assalam o Alaikum"other wise if they say "Hey/Hello", reply with "Hey Qabil Star, How are you? & How can i help you?".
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
# TIMING HELPER
# ---------------------------------------------------------

def log_time(label, start_time):

    elapsed = time.perf_counter() - start_time

    print(
        f"[TIMING] {label}: {elapsed:.3f} seconds"
    )

    return elapsed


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

        start = time.perf_counter()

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

        log_time("Pinecone connection", start)

        print("[RAG] Connected to Hybrid Pinecone index.")

    return _index


# ---------------------------------------------------------
# DENSE EMBEDDING MODEL
# ---------------------------------------------------------

def get_embeddings():

    global _embedding_model

    if _embedding_model is None:

        print("[RAG] Loading MiniLM model...")

        start = time.perf_counter()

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

        log_time("MiniLM model loading", start)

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

        start = time.perf_counter()

        with open(BM25_FILE, "rb") as file:
            _bm25_encoder = pickle.load(file)

        log_time("BM25 loading", start)

        print("[RAG] BM25 encoder loaded successfully.")

    return _bm25_encoder


# ---------------------------------------------------------
# CROSS-ENCODER RERANKER
# ---------------------------------------------------------

def get_reranker():

    global _reranker

    if _reranker is None:

        print("[RAG] Loading multilingual reranker...")

        start = time.perf_counter()

        _reranker = CrossEncoder(
            RERANKER_MODEL_NAME,
            max_length=256
        )

        log_time("Reranker loading", start)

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
            max_completion_tokens=4096,
            reasoning_effort="low",
            timeout=60,
            max_retries=1
        )

        print("[RAG] Groq initialized successfully.")

    return _llm

# ---------------------------------------------------------
# LANGUAGE DETECTION
# ---------------------------------------------------------

def detect_response_language(query):

    # Urdu script detection
    if any("\u0600" <= char <= "\u06FF" for char in query):
        return "Urdu script"

    # Common Roman Urdu words and phrases
    roman_urdu_words = {
        "kya", "hai", "hain", "ka", "ki", "ke",
        "ko", "mein", "se", "aur", "yeh", "woh",
        "mujhe", "batao", "btao", "chahiye",
        "kaise", "kyun", "kab", "kahan",
        "konsa", "konsay", "konsi", "karna",
        "mil", "sakta", "sakti", "hain",
        "kaise", "liye", "mera", "meri",
        "apna", "aap", "karein", "bata dein"
    }

    words = set(query.lower().replace("?", "").replace(",", "").split())

    matches = words.intersection(roman_urdu_words)

    if len(matches) >= 2:
        return "Roman Urdu"

    # Default language
    return "English"

# ---------------------------------------------------------
# CATALOGUE QUERY DETECTION
# ---------------------------------------------------------

def is_catalogue_query(query):

    query_lower = query.strip().lower()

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

    return (
        "course" in query_lower
        or "courses" in query_lower
    ) and any(
        phrase in query_lower
        for phrase in catalogue_phrases
    )


# ---------------------------------------------------------
# HYBRID RETRIEVAL
# ---------------------------------------------------------

def retrieve(query, k=TOP_K):

    total_start = time.perf_counter()

    clean_query = query.strip()

    if not clean_query:
        return []

    catalogue_query = is_catalogue_query(clean_query)

    print("\n[RAG] Starting retrieval...")
    print("[RAG] Catalogue query:", catalogue_query)

    # -----------------------------------------------------
    # LOAD COMPONENTS
    # -----------------------------------------------------

    start = time.perf_counter()

    index = get_index()
    dense_model = get_embeddings()
    bm25_encoder = get_bm25_encoder()

    log_time("Component initialization", start)

    # -----------------------------------------------------
    # DENSE EMBEDDING
    # -----------------------------------------------------

    start = time.perf_counter()

    dense_vector = dense_model.encode(
        clean_query,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).tolist()

    log_time("Dense embedding", start)

    # -----------------------------------------------------
    # BM25 ENCODING
    # -----------------------------------------------------

    start = time.perf_counter()

    sparse_result = bm25_encoder.encode_queries(
        [clean_query]
    )[0]

    sparse_vector = {
        "indices": sparse_result["indices"],
        "values": sparse_result["values"]
    }

    log_time("BM25 query encoding", start)

    # -----------------------------------------------------
    # PINECONE QUERY PARAMETERS
    # -----------------------------------------------------

    query_args = {
        "vector": dense_vector,
        "sparse_vector": sparse_vector,
        "namespace": PINECONE_NAMESPACE,
        "include_metadata": True
    }

    # -----------------------------------------------------
    # PINECONE SEARCH FUNCTIONS
    # -----------------------------------------------------

    def normal_search():

        return index.query(
            **query_args,
            top_k=CANDIDATE_TOP_K
        )

    def catalogue_search():

        return index.query(
            **query_args,
            top_k=CATALOGUE_TOP_K,
            filter={
                "url": {
                    "$eq": "https://banoqabil.pk/courses"
                }
            }
        )

    # -----------------------------------------------------
    # COLLECT CANDIDATES
    # -----------------------------------------------------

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
    # PARALLEL PINECONE SEARCH
    # -----------------------------------------------------

    start = time.perf_counter()

    if catalogue_query:

        with ThreadPoolExecutor(max_workers=2) as executor:

            normal_future = executor.submit(normal_search)
            catalogue_future = executor.submit(catalogue_search)

            normal_response = normal_future.result()
            catalogue_response = catalogue_future.result()

        add_candidates(normal_response.matches)
        add_candidates(catalogue_response.matches)

    else:

        normal_response = normal_search()
        add_candidates(normal_response.matches)

    log_time("Pinecone search", start)

    print(
        "[RAG] Unique candidates:",
        len(candidates)
    )

    if not candidates:
        log_time("Total retrieval", total_start)
        return []

    # -----------------------------------------------------
    # OPTIMIZED CANDIDATE SELECTION
    # -----------------------------------------------------

    start = time.perf_counter()

    if catalogue_query:

        listing_candidates = sorted(
            [
                item for item in candidates
                if item["url"] == "https://banoqabil.pk/courses"
            ],
            key=lambda x: x["score"],
            reverse=True
        )

        individual_candidates = sorted(
            [
                item for item in candidates
                if "/courses/" in item["url"]
                and item["url"] != "https://banoqabil.pk/courses"
            ],
            key=lambda x: x["score"],
            reverse=True
        )

        selected_candidates = (
            listing_candidates[:8]
            + individual_candidates[:4]
        )

        remaining_candidates = [
            item for item in candidates
            if item not in selected_candidates
        ]

        remaining_candidates.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        for item in remaining_candidates:

            if len(selected_candidates) >= 12:
                break

            selected_candidates.append(item)

        candidates = selected_candidates[:12]

    else:

        candidates = sorted(
            candidates,
            key=lambda x: x["score"],
            reverse=True
        )[:12]

    log_time("Candidate optimization", start)

    print(
        "[RAG] Candidates selected for reranking:",
        len(candidates)
    )

    # -----------------------------------------------------
    # CROSS-ENCODER RERANKING
    # -----------------------------------------------------

    start = time.perf_counter()

    reranker = get_reranker()

    pairs = [
        [clean_query, item["text"]]
        for item in candidates
    ]

    rerank_scores = reranker.predict(
        pairs,
        show_progress_bar=False,
        batch_size=8
    )

    for item, score in zip(candidates, rerank_scores):

        item["rerank_score"] = float(score)

    candidates.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    log_time("Cross-Encoder reranking", start)

    # -----------------------------------------------------
    # FINAL RESULT SELECTION
    # -----------------------------------------------------

    if catalogue_query:

        listing_chunks = [
            item for item in candidates
            if item["url"] == "https://banoqabil.pk/courses"
        ]

        individual_courses = [
            item for item in candidates
            if "/courses/" in item["url"]
            and item["url"] != "https://banoqabil.pk/courses"
        ]

        final_results = (
            listing_chunks[:10]
            + individual_courses[:5]
        )

    else:

        final_results = candidates[:k]

    print(
        "[RAG] Final retrieved contexts:",
        len(final_results)
    )

    if DEBUG_RAG:

        for item in final_results:

            print(
                "[RAG SOURCE]",
                item["title"],
                "|",
                item["url"],
                "| Score:",
                round(item["rerank_score"], 4)
            )

    log_time("Total retrieval", total_start)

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
    response_language = detect_response_language(query)

    print("[RAG] Detected response language:", response_language)

    user_prompt = f"""
RESPONSE LANGUAGE: {response_language}

MANDATORY LANGUAGE INSTRUCTION:
You MUST write your complete answer in {response_language}.

If RESPONSE LANGUAGE is English:
- Write only in English.
- Do not use Urdu or Hindi words.
- Do not write Roman Urdu.

If RESPONSE LANGUAGE is Roman Urdu:
- Write only in Roman Urdu.

If RESPONSE LANGUAGE is Urdu script:
- Write only in Urdu script.

BANO QABIL WEBSITE CONTEXT:

{context_text}

USER QUESTION:
{query}

INSTRUCTIONS:

Answer the user's question using only the context above.

If the user asks for all courses:
- Carefully collect course names from all relevant context chunks.
- List every clearly available course name.
- Do not invent missing course names.
- Keep the answer concise and organized.

If a detail is not available in the context, say so.
"""

    response = llm.invoke([
        ("system", SYSTEM_PROMPT),
        ("human", user_prompt)
    ])

    content = response.content

    print("\n[RAG DEBUG] Response type:", type(content))
    print("[RAG DEBUG] Raw content:", repr(content))

    print(
        "[RAG DEBUG] Response metadata:",
        response.response_metadata
    )

    if isinstance(content, list):

        text_parts = []

        for block in content:

            if isinstance(block, dict):

                if block.get("type") == "text":
                    text_parts.append(
                        block.get("text", "")
                    )

            elif isinstance(block, str):

                text_parts.append(block)

        content = "\n".join(text_parts)

    if not isinstance(content, str):
        content = str(content)

    content = content.strip()

    if not content:

        print(
            "[RAG ERROR] Groq returned empty content."
        )

        raise ValueError(
            "Groq returned an empty response. "
            f"Metadata: {response.response_metadata}"
        )

    return content


# ---------------------------------------------------------
# STREAMING ANSWER USING GROQ
# ---------------------------------------------------------

def generate_stream(query, contexts):

    llm = get_llm()

    context_text = format_context(contexts)
    response_language = detect_response_language(query)

    print("[RAG] Detected response language:", response_language)

    user_prompt = f"""
RESPONSE LANGUAGE: {response_language}

MANDATORY LANGUAGE INSTRUCTION:
You MUST write your complete answer in {response_language}.

If RESPONSE LANGUAGE is English:
- Write only in English.
- Do not use Urdu or Hindi words.
- Do not write Roman Urdu.

If RESPONSE LANGUAGE is Roman Urdu:
- Write only in Roman Urdu.

If RESPONSE LANGUAGE is Urdu script:
- Write only in Urdu script.

BANO QABIL WEBSITE CONTEXT:

{context_text}

USER QUESTION:
{query}

INSTRUCTIONS:

Answer the user's question using only the context above.

If the user asks for all courses:
- Carefully collect course names from all relevant context chunks.
- List every clearly available course name.
- Do not invent missing course names.
- Keep the answer concise and organized.

If a detail is not available in the context, say so.
"""

    for chunk in llm.stream([
        ("system", SYSTEM_PROMPT),
        ("human", user_prompt)
    ]):

        content = chunk.content

        if isinstance(content, str):
            if content:
                yield content

        elif isinstance(content, list):

            for block in content:

                if isinstance(block, dict):
                    if block.get("type") == "text":
                        text = block.get("text", "")
                        if text:
                            yield text

                elif isinstance(block, str):
                    if block:
                        yield block


# ---------------------------------------------------------
# MAIN ANSWER FUNCTION
# ---------------------------------------------------------

def answer(query, k=TOP_K):

    total_start = time.perf_counter()

    try:

        # RETRIEVAL

        retrieval_start = time.perf_counter()

        contexts = retrieve(
            query,
            k=k
        )

        retrieval_time = log_time(
            "Retrieval total",
            retrieval_start
        )

        if not contexts:

            return {
                "answer": (
                    "Sorry, I could'nt find this on Bano Qabil Website."
                ),
                "contexts": []
            }

        print("[RAG] Retrieved contexts:", len(contexts))
        print("[RAG] Sending context to Groq...")

        # GROQ GENERATION

        generation_start = time.perf_counter()

        generated_answer = generate(
            query,
            contexts
        )

        generation_time = log_time(
            "Groq generation",
            generation_start
        )

        print("\n[RAG] Generated Answer:")
        print(generated_answer)

        print("\n========== PERFORMANCE SUMMARY ==========")
        print(f"Retrieval:   {retrieval_time:.2f}s")
        print(f"Generation:  {generation_time:.2f}s")
        print(
            f"Total:       "
            f"{time.perf_counter() - total_start:.2f}s"
        )
        print("==========================================\n")

        return {
            "answer": generated_answer,
            "contexts": contexts
        }

    except Exception as e:

        print("[RAG ERROR]", repr(e))

        return {
            "answer": (
                "Sorry, a technical issue occurred while generating the response. Please try again."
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
