import streamlit as st
import time
from utils import (
    extract_text_from_pdfs,
    chunk_text,
    embed_texts,
    store_in_pinecone,
    retrieve_context,
    generate_answer,
    clear_pinecone
)

# --- Streamlit Setup ---
st.set_page_config(page_title="📚 EDUBOT", layout="wide")
st.title("📚 Ask Your PDFs")

# --- Run once per session ---
if "initialized" not in st.session_state:
    clear_pinecone()
    st.session_state["initialized"] = True
    st.session_state["indexed"] = False

# --- PDF Upload Section ---
st.subheader("📂 Upload PDFs")

uploaded_files = st.file_uploader(
    "Upload up to 3 PDF files (one by one or all together)",
    type=["pdf"],
    accept_multiple_files=True
)

process_btn = st.button("🚀 Process & Index PDFs")

if process_btn:
    if not uploaded_files:
        st.error("Please upload at least one PDF.")
    elif len(uploaded_files) > 3:
        st.error("⚠️ You can upload a maximum of 3 PDF files.")
    else:
        with st.spinner("🔍 Extracting, chunking, embedding, and uploading to Pinecone..."):
            text_data = extract_text_from_pdfs(uploaded_files)
            chunks = chunk_text(text_data)
            embeddings = embed_texts(chunks)
            store_in_pinecone(chunks, embeddings)
            st.session_state["indexed"] = True
            time.sleep(1)
        st.success("✅ PDFs processed and stored in Pinecone successfully!")

# --- Chat Interface ---
st.divider()
st.subheader("💬 Chat with Your PDFs")

if not st.session_state.get("indexed"):
    st.info("⬆️ Please upload and process PDFs first.")
else:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask something about your uploaded PDFs..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("🧠 Thinking..."):
                context = retrieve_context(prompt)
                if context is None:
                    answer = "❌ The question you asked doesn’t seem related to the uploaded PDF content."
                else:
                    answer = generate_answer(prompt, context)
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
