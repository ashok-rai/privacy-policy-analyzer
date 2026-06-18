"""Privacy Policy Analyzer — Streamlit Dashboard Entrypoint."""

import os
import tempfile

import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st
from sentence_transformers import SentenceTransformer

from src.generation import load_generator, rag_answer, no_retrieval_answer
from src.processor import build_policy_document, get_nlp
from src.retrieval import (
    build_indexes,
    create_chunks,
    gdpr_checklist,
    recall_at_k,
)


# ---------------------------------------------------------------------------
# Cached resource loaders (prevent memory leaks & redundant loading)
# ---------------------------------------------------------------------------

@st.cache_resource
def get_spacy_resource():
    """Load spaCy model once."""
    return get_nlp()


@st.cache_resource
def get_embedding_model():
    """Load SentenceTransformer once."""
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def get_generator_resources():
    """Load FLAN-T5 tokenizer + model once."""
    return load_generator()


# ---------------------------------------------------------------------------
# Streamlit page config
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Privacy Policy Analyzer", layout="wide")
st.title("Privacy Policy / Terms & Conditions Analyzer")
st.markdown(
    "Analyze any privacy policy via URL or PDF upload. "
    "Ask questions in plain language and get grounded answers powered by RAG."
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

for key in ("policy_doc", "index_data", "chunks"):
    if key not in st.session_state:
        st.session_state[key] = None


# ---------------------------------------------------------------------------
# 1. Input Section
# ---------------------------------------------------------------------------

st.header("1. Input Policy")

inp_col1, inp_col2 = st.columns([3, 1])
with inp_col1:
    url_input = st.text_input(
        "Enter a privacy policy URL",
        placeholder="https://policies.google.com/privacy",
    )
with inp_col2:
    uploaded_pdf = st.file_uploader("Or upload a PDF", type=["pdf"])

# ---------------------------------------------------------------------------
# 2. Analysis trigger
# ---------------------------------------------------------------------------

if st.button("Analyze Policy", type="primary"):
    # Validate input
    if not url_input.strip() and uploaded_pdf is None:
        st.warning("Please enter a URL or upload a PDF.")
        st.stop()

    with st.spinner("Processing policy (this may take a minute on first run)..."):
        try:
            # Ensure models are loaded (cached)
            get_spacy_resource()
            emb_model = get_embedding_model()
            tok, gen, dev = get_generator_resources()

            if uploaded_pdf is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_pdf.getvalue())
                    tmp_path = tmp.name
                try:
                    doc = build_policy_document(tmp_path, source_type="pdf")
                finally:
                    os.unlink(tmp_path)
            else:
                doc = build_policy_document(url_input.strip(), source_type="url")

            chunks = create_chunks(doc["clean_text"], chunk_size=800, overlap=100)
            chunk_texts = [c["text"] for c in chunks]
            index_data = build_indexes(chunk_texts, emb_model)

            st.session_state.policy_doc = doc
            st.session_state.chunks = chunks
            st.session_state.index_data = index_data

            st.success("Policy analyzed successfully!")

        except Exception as exc:
            st.error(f"Error processing policy: {exc}")
            st.session_state.policy_doc = None
            st.session_state.index_data = None
            st.session_state.chunks = None


# ---------------------------------------------------------------------------
# 3. Dashboard (only shown after a document has been processed)
# ---------------------------------------------------------------------------

if st.session_state.policy_doc is None:
    st.info("Submit a URL or PDF above to begin analysis.")
    st.stop()

doc = st.session_state.policy_doc
chunks = st.session_state.chunks
index_data = st.session_state.index_data

# ---- Summary ----
st.header("2. Policy Summary")
st.write(f"**Title:** {doc['title']}")
meta = doc["metadata"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Words", meta["word_count"])
m2.metric("Sentences", meta["sentence_count"])
m3.metric("Entities", meta["entity_count"])
m4.metric("Chunks", len(chunks))

# ---- Topics & GDPR ----
st.divider()
topic_col, gdpr_col = st.columns(2)

with topic_col:
    st.subheader("Main Topics (LDA)")
    if doc["topics"]:
        for t in doc["topics"]:
            st.write(f"**Topic {t['topic']}:** {', '.join(t['words'])}")
    else:
        st.write("Not enough sentences for topic modeling.")

with gdpr_col:
    st.subheader("GDPR Rights Checklist")
    gdpr = gdpr_checklist(doc["clean_text"])
    for right, ok in gdpr.items():
        st.write(f"{'✅' if ok else '❌'} {right}")

# ---- Entity Network ----
st.divider()
st.header("3. Entity Network")

network = doc["entity_network"]
metrics = network.get("metrics", {})

net_viz_col, net_meta_col = st.columns([3, 1])

with net_viz_col:
    G = nx.Graph()
    for node in network["nodes"]:
        G.add_node(node["id"], type=node.get("type", "unknown"))
    for edge in network["edges"]:
        G.add_edge(edge["from"], edge["to"], weight=edge.get("weight", 1))

    fig, ax = plt.subplots(figsize=(10, 8))
    if len(G.nodes) > 1:
        pos = nx.spring_layout(G, k=0.5, iterations=50, seed=42)
    else:
        pos = {list(G.nodes)[0]: (0, 0)} if G.nodes else {}

    node_colors = [
        "#e74c3c" if G.nodes[n].get("type") == "policy" else "#3498db"
        for n in G.nodes()
    ]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=800, alpha=0.9)
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.5, width=1.5)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)
    ax.set_title("Entity Network (Policy → Entities)")
    ax.axis("off")
    st.pyplot(fig)

with net_meta_col:
    st.write("**Network Metrics**")
    st.write(f"- Density: `{metrics.get('density', 0)}`")
    st.write(f"- Avg Degree: `{metrics.get('avg_degree', 0)}`")
    st.write(f"- Nodes: `{metrics.get('num_nodes', 0)}`")
    st.write(f"- Edges: `{metrics.get('num_edges', 0)}`")
    st.write("**Top Central Entities**")
    for ent, cent in metrics.get("top_centrality", [])[:5]:
        st.write(f"- {ent}: `{cent}`")

# ---- Recall@k Comparison ----
st.divider()
st.header("4. Retrieval Comparison (Recall@3)")
with st.spinner("Running evaluation..."):
    emb_model = get_embedding_model()
    recall_scores = recall_at_k(index_data, emb_model, k=3)

recall_col1, recall_col2, recall_col3 = st.columns(3)
recall_col1.metric("TF-IDF", f"{recall_scores['TF-IDF']:.2f}")
recall_col2.metric("Embeddings", f"{recall_scores['Embeddings']:.2f}")
recall_col3.metric("Hybrid", f"{recall_scores['Hybrid']:.2f}")

# ---- RAG Q&A Console ----
st.divider()
st.header("5. Ask a Question")

qa_col1, qa_col2 = st.columns([3, 1])
with qa_col2:
    retriever_choice = st.selectbox(
        "Retriever",
        ["hybrid", "dense", "tfidf"],
        help="Choose which retrieval strategy to use for fetching context chunks.",
    )
with qa_col1:
    question = st.text_input(
        "Your question",
        placeholder="What information does this policy collect?",
    )

compare_no_rag = st.checkbox("Also show no-retrieval baseline answer", value=False)

if question:
    with st.spinner("Retrieving context and generating answer..."):
        try:
            emb_model = get_embedding_model()
            tok, gen, dev = get_generator_resources()
            answer, used_chunks = rag_answer(
                question,
                index_data,
                emb_model,
                tok,
                gen,
                dev,
                retriever_name=retriever_choice,
            )
        except Exception as exc:
            st.error(f"RAG generation failed: {exc}")
            st.stop()

    st.markdown("### Answer")
    st.success(answer)

    if compare_no_rag:
        with st.spinner("Generating baseline answer (no retrieval)..."):
            baseline = no_retrieval_answer(question, tok, gen, dev)
        st.markdown("### Baseline (No Retrieval)")
        st.info(baseline)

    with st.expander("View retrieved chunks"):
        for chunk in used_chunks:
            st.write(f"**Chunk {chunk['chunk_id']}** (score: {chunk['score']:.4f})")
            st.text(chunk["text"][:600] + ("..." if len(chunk["text"]) > 600 else ""))
