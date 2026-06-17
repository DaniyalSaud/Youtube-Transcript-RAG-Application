# Here we will make the LLM client
#

from langchain_core.output_parsers.string import StrOutputParser
from langchain_groq import ChatGroq
from pydantic import SecretStr

from config import GROQ_API_KEY
from prompt_templates import prompt
from retriever import retrieve_chunks


def query_llm(query: str) -> str:
    if GROQ_API_KEY is None:
        raise ValueError("GROQ_API_KEY is not set")

    llm = ChatGroq(
        api_key=SecretStr(GROQ_API_KEY),
        model="openai/gpt-oss-120b",
        temperature=0,
        max_tokens=None,
        reasoning_format="parsed",
        timeout=None,
        max_retries=2,
    )
    # When querying, get the embeddings from the vector store and pass them as context to the LLM
    chunks = retrieve_chunks(query)
    context = ""

    if chunks is not None:
        for doc in chunks["documents"][0]:
            context += doc + "\n---\n"

    chain = prompt | llm | StrOutputParser()
    print(
        {
            "context": context,
            "query": query,
        }
    )

    response = chain.invoke(
        {
            "context": context,
            "query": query,
        }
    )

    print(f"LLM raw response: {response}")
    return response


if __name__ == "__main__":
    # Test it
    test_query = "What is the best monitor?"
    print(f"Querying LLM with: '{test_query}'")
    response = query_llm(test_query)
    print(f"LLM Response: {response}")
