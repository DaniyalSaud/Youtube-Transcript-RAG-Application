from typing import cast

import cohere
from langchain_core.documents import Document

from config import COHERE_API_KEY, COHERE_EMBED_MODEL

# Cohere Client
client = cohere.Client(api_key=COHERE_API_KEY)


def embed_transcript(transcript_chunks: list[Document]) -> list[list[float]]:
    response = client.embed(
        model=COHERE_EMBED_MODEL,
        input_type="search_document",
        texts=[chunk.page_content for chunk in transcript_chunks],
    )

    return cast(list[list[float]], response.embeddings)


def embed_query(query: str) -> list[float]:
    response = client.embed(
        model=COHERE_EMBED_MODEL,
        input_type="search_query",
        texts=[query],
    )

    embeddings = cast(list[list[float]], response.embeddings)
    return embeddings[0]


if __name__ == "__main__":
    sample_chunks = [
        Document(
            page_content="This is the first chunk of the transcript.",
            metadata={"source": "video1"},
        ),
        Document(
            page_content="This is the second chunk of the transcript.",
            metadata={"source": "video1"},
        ),
    ]

    embeddings = embed_transcript(sample_chunks)
    print(f"Embeddings for sample chunks: {embeddings}")
