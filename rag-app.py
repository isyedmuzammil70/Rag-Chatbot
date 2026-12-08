"""
PDF RAG chat app (Streamlit).

Run:
    pip install -r requirements.txt
    streamlit run app.py

.env file:
    OPENAI_API_KEY=...    # your Groq key
    GOOGLE_API_KEY=...    # Gemini embeddings
    PINECONE_API_KEY=...
"""

import hashlib
import os
import tempfile
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai.chat_models import ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

# ----------------------------- settings ----------------------------------- #
LLM_MODEL = "openai/gpt-oss-20b"
LLM_BASE_URL = "https://api.groq.com/openai/v1"
EMBEDDING_MODEL = "models/gemini-embedding-001"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
TOP_K = 4
UPLOAD_BATCH_SIZE = 50
HISTORY_TURNS = 4  # previous messages sent to the LLM so follow-ups work

PINECONE_INDEX_NAME = "pdf-rag-index"
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"

PROMPT_TEMPLATE = """
You are a Multi-Lingual Assistant. Give the answer in the language of the question.
Answer the question using ONLY the context below. If the answer is not in the
context, reply "I don't know".

Recent conversation (for follow-up questions):
{history}

Context:
{context}

Question: {question}
"""


class PlainListEmbeddings(GoogleGenerativeAIEmbeddings):
    """Return plain Python float lists so Pinecone can serialize them."""

    def embed_query(self, *args, **kwargs):
        return [float(x) for x in super().embed_query(*args, **kwargs)]

    def embed_documents(self, *args, **kwargs):
        return [[float(x) for x in v] for v in super().embed_documents(*args, **kwargs)]


# ----------------------------- helpers ------------------------------------ #
def check_keys():
    missing = []
    if not (os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY")):
        missing.append("OPENAI_API_KEY (your Groq key)")
    for k in ("GOOGLE_API_KEY", "PINECONE_API_KEY"):
        if not os.getenv(k):
            missing.append(k)
    return missing


@st.cache_resource
def get_embeddings():
    return PlainListEmbeddings(model=EMBEDDING_MODEL)


@st.cache_resource
def get_llm():
    return ChatOpenAI(
        openai_api_key=os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY"),
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        temperature=0,
    )


def ensure_index(pc, dimension):
    if PINECONE_INDEX_NAME not in pc.list_indexes().names():
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
        while not pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
            time.sleep(1)
    else:
        existing = pc.describe_index(PINECONE_INDEX_NAME).dimension
        if existing != dimension:
            raise RuntimeError(
                f"Index '{PINECONE_INDEX_NAME}' has dimension {existing}, "
                f"but embeddings produce {dimension}. Delete it or rename it."
            )
    return pc.Index(PINECONE_INDEX_NAME)


def namespace_count(index, namespace):
    summary = index.describe_index_stats().namespaces.get(namespace)
    return summary.vector_count if summary else 0


def fingerprint(files):
    sha = hashlib.sha256()
    for name, data in sorted(files, key=lambda f: f[0]):
        sha.update(name.encode("utf-8"))
        sha.update(data)
    return sha.hexdigest()[:16]


def load_pdf_bytes(name, data):
    """Read PDF bytes into per-page Documents with source + page metadata."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        pages = PyPDFLoader(tmp_path).load()
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return [
        Document(
            page_content=p.page_content,
            metadata={"source": name, "page": int(p.metadata.get("page", 0)) + 1},
        )
        for p in pages
        if p.page_content.strip()
    ]


def build_index(files, progress):
    """Chunk, embed and upload. Skips work if these PDFs were indexed before."""
    documents = []
    for name, data in files:
        documents.extend(load_pdf_bytes(name, data))
    if not documents:
        raise RuntimeError("No text could be extracted (scanned PDF?).")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)

    embeddings = get_embeddings()
    dimension = len(embeddings.embed_query("dimension probe"))
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = ensure_index(pc, dimension)

    namespace = f"pdf-{fingerprint(files)}"
    vectorstore = PineconeVectorStore(
        index=index, embedding=embeddings, namespace=namespace
    )

    if namespace_count(index, namespace) < len(chunks):
        ids = [f"{namespace}-{i}" for i in range(len(chunks))]
        total = len(chunks)
        for start in range(0, total, UPLOAD_BATCH_SIZE):
            batch = chunks[start:start + UPLOAD_BATCH_SIZE]
            batch_ids = ids[start:start + UPLOAD_BATCH_SIZE]
            for attempt in range(1, 6):
                try:
                    vectorstore.add_documents(batch, ids=batch_ids)
                    break
                except Exception:
                    if attempt == 5:
                        raise
                    time.sleep(10 * attempt)
            progress.progress(min(start + UPLOAD_BATCH_SIZE, total) / total)

        deadline = time.time() + 60
        while time.time() < deadline and namespace_count(index, namespace) < total:
            time.sleep(2)

    return vectorstore, len(chunks)


def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata.get('source')}, page {d.metadata.get('page')}]\n{d.page_content}"
        for d in docs
    )


def format_history(messages):
    recent = messages[-HISTORY_TURNS:]
    if not recent:
        return "(none)"
    return "\n".join(f"{m['role']}: {m['content']}" for m in recent)


def sources_text(docs):
    by_file = {}
    for d in docs:
        by_file.setdefault(d.metadata.get("source"), set()).add(d.metadata.get("page"))
    return "\n".join(
        f"- **{src}** (page {', '.join(str(p) for p in sorted(pages))})"
        for src, pages in by_file.items()
    )


# ----------------------------- UI ----------------------------------------- #
st.set_page_config(page_title="PDF Chat", page_icon="📄")
st.title("📄 Chat with your PDFs")

missing = check_keys()
if missing:
    st.error("Missing in your .env file: " + ", ".join(missing))
    st.stop()

st.session_state.setdefault("messages", [])
st.session_state.setdefault("vectorstore", None)

with st.sidebar:
    st.header("1. Upload PDFs")
    uploads = st.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True)

    if st.button("Process PDFs", type="primary", disabled=not uploads):
        files = [(u.name, u.getvalue()) for u in uploads]
        bar = st.progress(0.0, text="Indexing...")
        try:
            with st.spinner("Reading, embedding and uploading..."):
                st.session_state.vectorstore, n = build_index(files, bar)
            st.session_state.messages = []
            st.success(f"Ready: {len(files)} PDF(s), {n} chunks indexed.")
        except Exception as exc:
            st.error(f"{type(exc).__name__}: {exc}")
        finally:
            bar.empty()

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if st.session_state.vectorstore is None:
    st.info("Upload your PDF(s) in the sidebar and click **Process PDFs** to begin.")
elif question := st.chat_input("Ask a question about your PDFs"):
    history = format_history(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            retriever = st.session_state.vectorstore.as_retriever(
                search_kwargs={"k": TOP_K}
            )
            docs = retriever.invoke(question)
            chain = ChatPromptTemplate.from_template(PROMPT_TEMPLATE) | get_llm() | StrOutputParser()
            answer = st.write_stream(
                chain.stream(
                    {"context": format_docs(docs), "history": history, "question": question}
                )
            )
            if docs and not answer.strip().lower().startswith("i don't know"):
                with st.expander("Sources"):
                    st.markdown(sources_text(docs))
        except Exception as exc:
            answer = f"[error] {type(exc).__name__}: {exc}"
            st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})