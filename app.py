import os
from pathlib import Path

import pandas as pd
import streamlit as st

from evaluate import run_quick_eval
from prompts import PROMPT_STYLES, build_prompt
from rag import (
    LocalEmbedder,
    build_context,
    clear_collection,
    collect_documents,
    ensure_collection,
    get_default_paths,
    get_generator,
    query_collection,
    save_uploaded_files,
    upsert_chunks,
)


APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
SAMPLE_DIR = APP_DIR / "sample_docs"
PERSIST_DIR = APP_DIR / "chroma_db"

BACKEND = os.getenv("BACKEND", "ollama")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
#HF_MODEL = os.getenv("HF_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
HF_MODEL = "google/flan-t5-base"
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "climate_rag_lab")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))

PROMPT_EXPLANATIONS = {
    "Zero-shot concise": """
Zero-shot concise

This mode gives the language model the user question and the retrieved context, but it does not provide any examples.
The model must infer the expected response style directly from the instructions.
This is useful as a baseline because it shows how the model performs with minimal guidance.
""".strip(),

    "Few-shot climate analyst": """
Few-shot climate analyst

This mode includes short example question-answer pairs directly in the prompt.
These examples demonstrate the intended structure of the answer, including summary, evidence, and confidence.
In this app, the few-shot examples are written directly inside prompts.py in the build_prompt() function.
""".strip(),

    "Evidence-first reasoning": """
Evidence-first reasoning

This mode tells the model to present supporting evidence from the retrieved context before giving a final answer.
It is designed to encourage grounded responses and reduce unsupported claims.
In this app, the evidence-first structure is also defined in prompts.py in the build_prompt() function.
""".strip(),
}

CHUNKING_NOTE = """
Chunking divides a long document into smaller overlapping pieces so that the retrieval system can search the document more effectively.
Top-k retrieval controls how many of the most similar chunks are passed into the prompt for answer generation.

Note to students: chunking and k retrieval will be discussed in greater detail in upcoming lectures.
""".strip()


st.set_page_config(page_title="Climate RAG Lab", page_icon="🌍", layout="wide")


@st.cache_resource(show_spinner=False)
def get_embedder(model_name: str):
    return LocalEmbedder(model_name)


@st.cache_resource(show_spinner=False)
def get_collection(persist_dir: str, name: str):
    return ensure_collection(persist_dir, name)


@st.cache_resource(show_spinner=False)
def get_text_generator(backend: str, ollama_url: str, ollama_model: str, hf_model: str):
    return get_generator(backend, ollama_url, ollama_model, hf_model)


def sidebar_block():
    st.sidebar.title("Climate RAG Lab")
    st.sidebar.caption("Streamlit starter app for a local or Colab-friendly open-source RAG demo.")

    st.sidebar.subheader("Backend")
    backend = st.sidebar.selectbox(
        "Generation backend",
        options=["ollama", "hf"],
        index=0 if BACKEND == "ollama" else 1,
        help="Use Ollama for local Docker; use HF for a Colab-style notebook run.",
    )
    model_name = st.sidebar.text_input(
        "Generator model",
        value=OLLAMA_MODEL if backend == "ollama" else HF_MODEL,
    )
    embed_model = st.sidebar.text_input("Embedding model", value=EMBED_MODEL)
    prompt_style = st.sidebar.selectbox("Prompt style", list(PROMPT_STYLES.keys()))
    top_k = st.sidebar.slider("Top-k retrieved chunks", min_value=2, max_value=8, value=TOP_K)
    chunk_size = st.sidebar.slider("Chunk size (characters)", min_value=400, max_value=1600, value=CHUNK_SIZE, step=100)
    overlap = st.sidebar.slider("Chunk overlap", min_value=50, max_value=400, value=CHUNK_OVERLAP, step=25)

    st.sidebar.subheader("Prompt style notes")
    st.sidebar.write(PROMPT_STYLES[prompt_style])
    st.sidebar.caption("The selected prompting style is used for both sample documents and uploaded documents.")

    return backend, model_name, embed_model, prompt_style, top_k, chunk_size, overlap


def main():
    backend, model_name, embed_model_name, prompt_style, top_k, chunk_size, overlap = sidebar_block()
    embedder = get_embedder(embed_model_name)
    collection = get_collection(str(PERSIST_DIR), COLLECTION_NAME)
    generator = get_text_generator(backend, OLLAMA_BASE_URL, model_name if backend == "ollama" else OLLAMA_MODEL, model_name if backend == "hf" else HF_MODEL)

    st.title("🌍 Climate LLM App Lab")
    st.write(
        "Upload climate documents, index them, and compare three prompting modes using a local open-source stack."
    )

    col_a, col_b = st.columns([1.2, 1.0])

    with col_a:
        st.subheader("1) Build the index")
        use_sample = st.checkbox("Include bundled sample climate notes", value=False)
        uploaded_files = st.file_uploader(
            "Upload .txt, .md, or .pdf files",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
        )

        c1, c2 = st.columns(2)
        if c1.button("Index documents", use_container_width=True):
            saved_paths = save_uploaded_files(uploaded_files or [], str(DATA_DIR)) if uploaded_files else []
            paths = []
            if use_sample:
                paths.extend(get_default_paths(str(SAMPLE_DIR)))
            paths.extend(saved_paths)

            if not paths:
                st.warning("No documents selected.")
            else:
                removed = clear_collection(collection)
                records = collect_documents(paths, chunk_size, overlap)
                inserted = upsert_chunks(collection, embedder, records)
                st.success(
                    f"Cleared {removed} old chunks and indexed {inserted} chunks from {len(paths)} document(s)."
                )


        if c2.button("Show current collection size", use_container_width=True):
            st.info(f"Collection count: {collection.count()}")

        st.subheader("2) Ask a question")
        question = st.text_area(
            "Question",
            value="Summarize the main climate risks discussed in the indexed documents.",
            height=100,
        )

        ask = st.button("Run RAG", type="primary", use_container_width=True)
        if ask:
            if collection.count() == 0:
                st.error("Please index some documents first.")
            else:
                hits = query_collection(collection, embedder, question, top_k=top_k)
                context = build_context(hits)
                prompt = build_prompt(prompt_style, question, context)
                answer = generator.generate(prompt, max_new_tokens=350, temperature=0.1)
                st.markdown("### Answer")
                st.write(answer)
                with st.expander("Prompt sent to the model"):
                    st.code(prompt)

                st.markdown("### Retrieved chunks")
                for i, hit in enumerate(hits, start=1):
                    with st.container(border=True):
                        st.markdown(f"**{i}. {hit['source']}** — similarity `{hit['score']}`")
                        st.write(hit["text"])

    with col_b:
        st.subheader("Lab defaults")
        defaults_df = pd.DataFrame(
            [
                ["Generator", model_name],
                ["Backend", backend],
                ["Embedding", embed_model_name],
                ["Chunk size", chunk_size],
                ["Overlap", overlap],
                ["Top-k", top_k],
                ["Prompt style", prompt_style],
            ],
            columns=["Setting", "Value"],
        )
        st.dataframe(defaults_df, hide_index=True, use_container_width=True)

        if backend == "ollama":
            available = []
            try:
                available = generator.list_models()
            except Exception:
                available = []
            st.subheader("Ollama status")
            if available:
                st.success(f"Connected to Ollama at {OLLAMA_BASE_URL}")
                st.caption("Installed models: " + ", ".join(available))
                if model_name not in available:
                    st.warning(f"Model `{model_name}` is not installed yet. Pull it before using this app.")
                    st.code(f"docker exec -it climate-rag-ollama ollama pull {model_name}")
            else:
                st.warning("Could not list Ollama models. If you are in Docker, wait for the service to start.")

        st.subheader("3) Quick evaluation")
        st.caption("A lightweight harness: retrieval hit, lexical groundedness, keyword coverage, and an optional judge-style score.")
        if st.button("Run quick evaluation", use_container_width=True):
            if collection.count() == 0:
                st.error("Index documents first.")
            else:
                eval_df = run_quick_eval(collection, embedder, generator, prompt_style, top_k=top_k)
                st.dataframe(eval_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download evaluation CSV",
                    data=eval_df.to_csv(index=False).encode("utf-8"),
                    file_name="rag_eval_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        st.subheader("Prompting and retrieval notes for demonstration")

        note_choice = st.selectbox(
            "Select a concept to display",
            options=[
                "Zero-shot concise",
                "Few-shot climate analyst",
                "Evidence-first reasoning",
                "Chunking and top-k retrieval",
            ],
        )

        if note_choice in PROMPT_EXPLANATIONS:
            st.text(PROMPT_EXPLANATIONS[note_choice])
        else:
            st.text(CHUNKING_NOTE)

        st.caption(
            "These prompting modes apply to both bundled sample documents and newly uploaded documents because the selected prompt style is applied after retrieval, regardless of document source."
        )

        st.subheader("Note")
        st.info(
            "RAG mechanics will be dicussed in upcoming lectures. This lab focuses on deployment, model choice, prompting, and evaluation."
        )


if __name__ == "__main__":
    main()
