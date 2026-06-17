from chromadb.api.models.Collection import Collection

from config import TOP_K
from embeddings import embed_query
from vector_store import get_vector_store


def retrieve_chunks(query: str):
    query_embedding = embed_query(query)
    vector_store: Collection = get_vector_store()

    response = vector_store.query(
        query_embeddings=query_embedding,
        n_results=TOP_K,
    )

    return response


if __name__ == "__main__":
    query = "What is the best monitor?"
    print(f"Retrieving chunks for query: '{query}'")
    print(retrieve_chunks(query))
