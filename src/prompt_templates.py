from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant that answers questions based on the provided context from YouTube video transcripts. Use the context to provide accurate and concise answers to the user's queries.",
        ),
        (
            "human",
            "{context}\n\nQuestion: {query}",
        ),
    ]
)
