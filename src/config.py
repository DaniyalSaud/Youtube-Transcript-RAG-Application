import os

from dotenv import load_dotenv

load_dotenv()

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP"))

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
CHROMADB_PATH = os.getenv("CHROMADB_PATH")
COHERE_DIMENSIONS = int(os.getenv("COHERE_DIMENSIONS"))
COHERE_EMBED_MODEL = os.getenv("COHERE_EMBED_MODEL")
TOP_K = int(os.getenv("TOP_K"))

test_url = "https://www.youtube.com/watch?v=JAPMSoM6U7w"
test_video_id = "JAPMSoM6U7w"

if __name__ == "__main__":
    print(f"CHUNK_SIZE: {CHUNK_SIZE}")
    print(f"CHUNK_OVERLAP: {CHUNK_OVERLAP}")
    print(f"GROQ_API_KEY: {GROQ_API_KEY}")
    print(f"COHERE_API_KEY: {COHERE_API_KEY}")
