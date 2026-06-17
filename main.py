import sys
from pathlib import Path

import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import chunking
import ingestion
import llm_client
import vector_store


def _initialize_state() -> None:
    defaults = {
        "loaded_url": "",
        "loaded_video_id": "",
        "chat_ready": False,
        "messages": [],
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_chat() -> None:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "The video is loaded. Ask me anything about its transcript.",
        }
    ]


@st.cache_data(show_spinner=False)
def _load_video(video_id: str):
    chunks = chunking.load_and_chunk_transcript(video_id)
    store = vector_store.get_vector_store()
    vector_store.add_to_vector_store(store, chunks)
    return len(chunks)


def _handle_load(url: str) -> None:
    video_id = ingestion.extract_video_id_from_url(url)

    if st.session_state.loaded_video_id != video_id:
        with st.spinner("Fetching transcript and building the vector store..."):
            chunk_count = _load_video(video_id)
        st.session_state.loaded_video_id = video_id
        st.session_state.loaded_url = url
        st.session_state.chat_ready = True
        _reset_chat()
        st.success(f"Loaded video {video_id} with {chunk_count} chunks.")
    else:
        st.session_state.chat_ready = True
        st.session_state.loaded_url = url
        if not st.session_state.messages:
            _reset_chat()
        st.info("That video is already loaded. You can keep chatting.")


def main() -> None:
    st.set_page_config(page_title="YouTube Chatbot", page_icon="🎥", layout="centered")
    _initialize_state()

    st.title("YouTube Transcript Chatbot")
    st.caption("Paste a YouTube URL, load it, and then chat with the transcript.")

    url = st.text_input(
        "YouTube URL",
        value=st.session_state.loaded_url or "",
        placeholder="https://www.youtube.com/watch?v=...",
    )

    load_clicked = st.button("Load URL", type="primary", use_container_width=True)

    if load_clicked:
        if not url.strip():
            st.warning("Please enter a YouTube URL first.")
        else:
            try:
                _handle_load(url.strip())
            except Exception as exc:
                st.session_state.chat_ready = False
                st.error(f"Could not load the video: {exc}")

    if st.session_state.chat_ready:
        st.divider()

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        prompt = st.chat_input("Ask a question about this video")
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            try:
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        response = llm_client.query_llm(prompt)
                        st.markdown(response)
                st.session_state.messages.append(
                    {"role": "assistant", "content": response}
                )
            except Exception as exc:
                error_message = f"Sorry, I couldn't answer that: {exc}"
                with st.chat_message("assistant"):
                    st.error(error_message)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message}
                )
    else:
        st.info("Load a YouTube URL to unlock the chat interface.")


if __name__ == "__main__":
    main()
