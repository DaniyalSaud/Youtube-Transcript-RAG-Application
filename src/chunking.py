from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import *
from ingestion import get_transcript


def load_and_chunk_transcript(video_id: str) -> list[Document]:
    (transcript, video_id) = get_transcript(video_id)

    # making Chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.create_documents([transcript], metadatas=[{"source": video_id}])
    print(f"Total chunks created: {len(chunks)}")

    return chunks


if __name__ == "__main__":
    chunks = load_and_chunk_transcript(test_video_id)

    print(f"Sample chunk: {chunks[0]}")
