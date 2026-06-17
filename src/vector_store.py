from datetime import datetime
from typing import Any, cast

import chromadb
from chromadb.api.models.Collection import Collection

# from chromadb.types import Collection
from langchain_core.documents import Document

from chunking import load_and_chunk_transcript
from config import CHROMADB_PATH, test_video_id
from embeddings import embed_transcript


def get_vector_store() -> Collection:
    if CHROMADB_PATH is None:
        raise ValueError("CHROMADB_PATH is not set")

    client = chromadb.PersistentClient(path=CHROMADB_PATH)
    collection = client.get_or_create_collection(
        name="transcripts",
        embedding_function=None,
        metadata={
            "description": "A collection of YouTube video transcripts and their embeddings.",
            "created_at": str(datetime.now()),
        },
        configuration={"hnsw": {"space": "cosine"}},
    )

    return collection


def add_to_vector_store(collection: Collection, transcript_chunks: list[Document]):
    # Create Embeddings for the transcript chunks
    embeddings = embed_transcript(transcript_chunks)
    ids = [f"chunk_{i}_{str(datetime.now())}" for i in range(len(transcript_chunks))]

    collection.add(
        ids=ids,
        embeddings=cast(Any, embeddings),
        documents=[chunk.page_content for chunk in transcript_chunks],
        metadatas=[
            {"source": chunk.metadata.get("source", "unknown")}
            for chunk in transcript_chunks
        ],
    )

    print(f"Added {len(transcript_chunks)} chunks to the vector store.")


if __name__ == "__main__":
    print("Initializing vector store...")
    vector_store = get_vector_store()
    print("Vector store initialized successfully.")

    transcript_chunks = load_and_chunk_transcript(test_video_id)

    vector_store = get_vector_store()

    add_to_vector_store(vector_store, transcript_chunks)
