import os
import time

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

# Pinecone connection
pc = Pinecone(
    api_key=os.environ["PINECONE_API_KEY"]
)

# New index name
INDEX_NAME = "banoqabil-minilm-index"

# Check if index already exists
existing_indexes = pc.list_indexes().names()

if INDEX_NAME in existing_indexes:

    print("MiniLM index already exists!")

else:

    print("Creating new MiniLM index...")

    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

    print("Index creation request submitted!")

# Wait until index is ready
print("\nWaiting for index to become ready...")

while True:

    description = pc.describe_index(INDEX_NAME)

    if description.status.ready:
        break

    time.sleep(3)

print("\nSUCCESS! MiniLM index is ready.")

print("Name:", description.name)
print("Dimension:", description.dimension)
print("Metric:", description.metric)
print("Host:", description.host)