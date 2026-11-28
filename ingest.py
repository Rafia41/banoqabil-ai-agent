
import os
import time
import json
import hashlib
import pickle

from collections import deque
from urllib.parse import urljoin, urldefrag, urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from pinecone_text.sparse import BM25Encoder

load_dotenv()


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

SITE = os.getenv("SITE_URL", "https://banoqabil.pk/")

INDEX_NAME = "banoqabil-hybrid-index"
NAMESPACE = "banoqabil"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BM25_FILE = "bm25_encoder.pkl"

MAX_PAGES = 150
UPSERT_BATCH_SIZE = 50

DENSE_DIMENSION = 384

SKIP = (
    ".pdf", ".jpg", ".jpeg", ".png", ".gif",
    ".svg", ".zip", ".mp4", ".webp"
)


# ---------------------------------------------------------
# PINECONE CONNECTION AND INDEX
# ---------------------------------------------------------

pc = Pinecone(
    api_key=os.environ["PINECONE_API_KEY"]
)

existing_indexes = pc.list_indexes().names()

if INDEX_NAME not in existing_indexes:

    print("Creating new Hybrid Pinecone index...")

    pc.create_index(
        name=INDEX_NAME,
        dimension=DENSE_DIMENSION,
        metric="dotproduct",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

    print("Index creation submitted!")

while True:

    description = pc.describe_index(INDEX_NAME)

    if description.status.ready:
        break

    time.sleep(3)

if description.dimension != DENSE_DIMENSION:
    raise ValueError(
        f"Index dimension must be {DENSE_DIMENSION}."
    )

if description.metric != "dotproduct":
    raise ValueError(
        "Hybrid index must use dotproduct metric."
    )

index = pc.Index(INDEX_NAME)

print("\nConnected to:", INDEX_NAME)
print("Dimension:", description.dimension)
print("Metric:", description.metric)


# ---------------------------------------------------------
# LOAD DENSE EMBEDDING MODEL
# ---------------------------------------------------------

print("\nLoading MiniLM model...")

model = SentenceTransformer(MODEL_NAME)

if model.get_embedding_dimension() != DENSE_DIMENSION:
    raise ValueError("Unexpected MiniLM embedding dimension.")

print("MiniLM model loaded successfully!")


# ---------------------------------------------------------
# URL NORMALIZATION
# ---------------------------------------------------------

def normalize_url(url):

    url, _ = urldefrag(url)

    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        return None

    clean_url = parsed._replace(
        query="",
        fragment=""
    ).geturl()

    return clean_url.rstrip("/")


# ---------------------------------------------------------
# WEBSITE CRAWLER
# ---------------------------------------------------------

def crawl_website():

    print("\nStarting website crawling...")

    start_url = normalize_url(SITE)

    base_host = urlparse(start_url).netloc.lower()

    allowed_hosts = {
        base_host,
        base_host.replace("www.", "")
    }

    if not base_host.startswith("www."):
        allowed_hosts.add("www." + base_host)

    visited = set()
    queue = deque([start_url])
    pages = []

    session = requests.Session()

    session.headers.update({
        "User-Agent": "Mozilla/5.0 BanoQabilRAGBot/1.0"
    })

    while queue and len(visited) < MAX_PAGES:

        current_url = queue.popleft()

        if current_url in visited:
            continue

        visited.add(current_url)

        try:

            response = session.get(
                current_url,
                timeout=20
            )

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type", ""
            )

            if "text/html" not in content_type:
                continue

            soup = BeautifulSoup(
                response.text,
                "html.parser"
            )

            for link in soup.find_all("a", href=True):

                next_url = normalize_url(
                    urljoin(current_url, link["href"])
                )

                if not next_url:
                    continue

                parsed = urlparse(next_url)

                if parsed.netloc.lower() not in allowed_hosts:
                    continue

                if parsed.path.lower().endswith(SKIP):
                    continue

                if next_url not in visited:
                    queue.append(next_url)

            for element in soup([
                "script",
                "style",
                "noscript",
                "svg",
                "iframe",
                "header",
                "footer",
                "nav",
                "aside"
            ]):
                element.decompose()

            main = (
                soup.find("main")
                or soup.find("article")
                or soup.find(attrs={"role": "main"})
                or soup.body
                or soup
            )

            title = (
                soup.title.get_text(strip=True)
                if soup.title else ""
            )

            meta = soup.find(
                "meta",
                attrs={"name": "description"}
            )

            description_text = (
                meta.get("content", "")
                if meta else ""
            )

            text = main.get_text(
                separator=" ",
                strip=True
            )

            text = f"{description_text}\n{text}".strip()

            if len(text) > 200:

                pages.append({
                    "url": current_url,
                    "title": title,
                    "text": text
                })

                print(
                    f"[{len(pages)}] Crawled: {current_url}"
                )

        except Exception as error:

            print(
                f"[CRAWL ERROR] {current_url}: {error}"
            )

    session.close()

    print("\nTotal website pages:", len(pages))

    return pages


# ---------------------------------------------------------
# LOAD JSON KNOWLEDGE BASE
# ---------------------------------------------------------

def load_json_data(filename):

    if not os.path.exists(filename):

        print(
            f"\n{filename} not found. Skipping JSON data."
        )

        return []

    print(f"\nLoading {filename}...")

    with open(filename, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        records = data

    elif isinstance(data, dict):
        records = data.get("pages", [data])

    else:
        records = []

    pages = []

    for item in records:

        if not isinstance(item, dict):
            continue

        text = item.get("text", "")

        if not text:
            continue

        pages.append({
            "url": item.get("url", "local-json"),
            "title": item.get(
                "title",
                "Bano Qabil Knowledge Base"
            ),
            "text": text
        })

    print("JSON records loaded:", len(pages))

    return pages


# ---------------------------------------------------------
# CREATE CHUNKS
# ---------------------------------------------------------

def create_chunks(pages):

    print("\nCreating text chunks...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = []

    for page in pages:

        texts = splitter.split_text(page["text"])

        for i, chunk_text in enumerate(texts):

            chunk_id = hashlib.md5(
                f'{page["url"]}-{i}'.encode("utf-8")
            ).hexdigest()

            chunks.append({
                "id": chunk_id,
                "text": chunk_text,
                "url": page["url"],
                "title": page["title"]
            })

    print("Total chunks created:", len(chunks))

    return chunks


# ---------------------------------------------------------
# REMOVE DUPLICATE CHUNKS
# ---------------------------------------------------------

def deduplicate_chunks(chunks):

    unique = {}
    seen_content = set()

    for item in chunks:

        normalized = " ".join(
            item["text"].lower().split()
        )

        if normalized in seen_content:
            continue

        seen_content.add(normalized)
        unique[item["id"]] = item

    result = list(unique.values())

    print("Unique chunks:", len(result))

    return result


# ---------------------------------------------------------
# BM25 SPARSE EMBEDDINGS
# ---------------------------------------------------------

def create_bm25_encoder(chunks):

    print("\nTraining BM25 encoder...")

    corpus = [
        item["text"] for item in chunks
    ]

    encoder = BM25Encoder()

    encoder.fit(corpus)

    with open(BM25_FILE, "wb") as file:

        pickle.dump(
            encoder,
            file
        )

    print("BM25 encoder saved:", BM25_FILE)

    return encoder


# ---------------------------------------------------------
# DENSE + SPARSE VECTOR GENERATION
# ---------------------------------------------------------

def generate_and_upload(chunks, bm25_encoder):

    if not chunks:

        print("No chunks available!")
        return

    print("\nGenerating dense MiniLM embeddings...")

    texts = [
        item["text"] for item in chunks
    ]

    dense_embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    print("\nGenerating BM25 sparse vectors...")

    sparse_embeddings = bm25_encoder.encode_documents(
        texts
    )

    if dense_embeddings.shape[1] != DENSE_DIMENSION:
        raise ValueError("Invalid dense vector dimension.")

    print("\nUploading hybrid vectors to Pinecone...")

    for start in range(0, len(chunks), UPSERT_BATCH_SIZE):

        end = start + UPSERT_BATCH_SIZE

        batch_chunks = chunks[start:end]

        batch_dense = dense_embeddings[start:end]

        batch_sparse = sparse_embeddings[start:end]

        vectors = []

        for item, dense, sparse in zip(
            batch_chunks,
            batch_dense,
            batch_sparse
        ):

            vectors.append({
                "id": item["id"],

                "values": dense.tolist(),

                "sparse_values": {
                    "indices": sparse["indices"],
                    "values": sparse["values"]
                },

                "metadata": {
                    "text": item["text"],
                    "url": item["url"],
                    "title": item["title"]
                }
            })

        index.upsert(
            vectors=vectors,
            namespace=NAMESPACE
        )

        print(
            f"Uploaded {min(end, len(chunks))}"
            f" / {len(chunks)}"
        )

        time.sleep(0.2)

    print("\nHybrid upload completed successfully!")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print("=" * 55)
    print("BANO QABIL - HYBRID RAG INGESTION")
    print("=" * 55)

    website_pages = crawl_website()

    json_pages = load_json_data(
        "banoqabil_kb.json"
    )

    all_pages = website_pages + json_pages

    print("\nTotal pages and JSON records:", len(all_pages))

    if not all_pages:

        print("No data found. Stopping.")
        return

    chunks = create_chunks(all_pages)

    chunks = deduplicate_chunks(chunks)

    if not chunks:
        print("No unique chunks found.")
        return

    bm25_encoder = create_bm25_encoder(chunks)

    generate_and_upload(
        chunks,
        bm25_encoder
    )

    print("\nChecking hybrid index statistics...")

    stats = index.describe_index_stats()

    print(stats)

    print("\n" + "=" * 55)
    print("HYBRID INGESTION FINISHED!")
    print("=" * 55)


if __name__ == "__main__":
    main()
