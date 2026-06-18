"""Part A: Data collection, pre-processing, NLP analysis, and entity network."""

import re
import subprocess
import sys
from typing import List, Tuple, Dict, Any

import networkx as nx
import numpy as np
import requests
import spacy
from bs4 import BeautifulSoup
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


def _load_spacy_model():
    """Load spaCy model, downloading it if necessary."""
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        subprocess.check_call(
            [sys.executable, "-m", "spacy", "download", "en_core_web_sm"]
        )
        return spacy.load("en_core_web_sm")


_nlp = None


def get_nlp():
    """Lazy singleton for spaCy nlp object."""
    global _nlp
    if _nlp is None:
        _nlp = _load_spacy_model()
    return _nlp


# ---------------------------------------------------------------------------
# A.1 Data collection
# ---------------------------------------------------------------------------

def fetch_from_url(url: str, timeout: int = 20) -> Tuple[str, str]:
    """Scrape a policy web page and return (title, text), stripping site chrome."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to download URL: {exc}")

    soup = BeautifulSoup(response.text, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else url

    for tag in soup(
        ["nav", "footer", "header", "script", "style", "aside", "form", "button", "noscript"]
    ):
        tag.decompose()

    parts = [el.get_text(" ", strip=True) for el in soup.find_all(["h1", "h2", "h3", "p", "li"])]
    text = " ".join(p for p in parts if p)
    return title, text


def fetch_from_pdf(path: str) -> Tuple[str, str]:
    """Read a policy PDF and return (title, text)."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(f"pypdf is required to read PDFs: {exc}")

    try:
        reader = PdfReader(path)
    except Exception as exc:
        raise RuntimeError(f"Corrupt or unreadable PDF: {exc}")

    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n".join(pages)
    title = path.split("/")[-1]
    return title, text


# ---------------------------------------------------------------------------
# A.2 Pre-processing
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Light cleaning that keeps casing and punctuation (needed for NER + sentence split)."""
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[\u200b\xa0]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess(raw_text: str) -> Dict[str, Any]:
    """spaCy pipeline -> sentences, entities, lemmas."""
    cleaned = clean_text(raw_text)
    doc = get_nlp()(cleaned)
    sentences = [s.text.strip() for s in doc.sents if len(s.text.strip()) > 25]
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    lemmas = [
        t.lemma_.lower()
        for t in doc
        if not t.is_stop and not t.is_punct and t.is_alpha
    ]
    return {"clean_text": cleaned, "sentences": sentences, "entities": entities, "lemmas": lemmas}


# ---------------------------------------------------------------------------
# A.3 LDA Topic Modeling
# ---------------------------------------------------------------------------

def get_topics(sentences: List[str], n_topics: int = 4, n_words: int = 8) -> List[Dict[str, Any]]:
    """Run LDA over the policy sentences and return top words per topic."""
    if len(sentences) < n_topics:
        return []

    vectorizer = CountVectorizer(stop_words="english", max_df=0.9, min_df=2)
    dtm = vectorizer.fit_transform(sentences)
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
    lda.fit(dtm)
    vocab = vectorizer.get_feature_names_out()

    topics = []
    for idx, comp in enumerate(lda.components_):
        top_words = [vocab[i] for i in comp.argsort()[-n_words:][::-1]]
        topics.append({"topic": idx + 1, "words": top_words})
    return topics


# ---------------------------------------------------------------------------
# A.4 Entity Network
# ---------------------------------------------------------------------------

def build_entity_network(entities: List[Tuple[str, str]], title: str = "Policy") -> Dict[str, Any]:
    """Create an entity graph and return JSON-ready network data plus metrics."""
    G = nx.Graph()
    G.add_node(title, type="policy")

    keep = {"ORG", "LAW", "GPE", "DATE", "PERSON", "PRODUCT"}
    seen = {}
    for text_, label in entities:
        if label in keep and len(text_) > 1:
            seen[(text_, label)] = seen.get((text_, label), 0) + 1

    top = sorted(seen.items(), key=lambda x: -x[1])[:20]
    network = {"nodes": [{"id": title, "type": "policy"}], "edges": []}

    for (text_, label), count in top:
        G.add_node(text_, type=label)
        G.add_edge(title, text_, weight=count)
        network["nodes"].append({"id": text_, "type": label, "count": count})
        network["edges"].append({"from": title, "to": text_, "weight": count})

    # Compute metrics for dashboard display
    if len(G.nodes) > 1:
        network["metrics"] = {
            "density": round(nx.density(G), 4),
            "avg_degree": round(np.mean([d for _, d in G.degree()]), 4),
            "num_nodes": G.number_of_nodes(),
            "num_edges": G.number_of_edges(),
        }
        try:
            centrality = nx.degree_centrality(G)
            # Exclude the central policy node to show most important entities
            network["metrics"]["top_centrality"] = sorted(
                [(n, round(c, 4)) for n, c in centrality.items() if n != title],
                key=lambda x: -x[1],
            )[:5]
        except Exception:
            network["metrics"]["top_centrality"] = []
    else:
        network["metrics"] = {
            "density": 0.0,
            "avg_degree": 0.0,
            "num_nodes": 1,
            "num_edges": 0,
            "top_centrality": [],
        }

    return network


# ---------------------------------------------------------------------------
# A.5 PolicyDocument builder
# ---------------------------------------------------------------------------

def build_policy_document(source: str, source_type: str = "auto") -> Dict[str, Any]:
    """Part A end-to-end: source -> PolicyDocument dict."""
    if source_type == "auto":
        source_type = "url" if str(source).startswith("http") else "pdf"

    if source_type == "url":
        title, raw = fetch_from_url(source)
    else:
        title, raw = fetch_from_pdf(source)

    pre = preprocess(raw)
    topics = get_topics(pre["sentences"])
    network = build_entity_network(pre["entities"], title=title[:40])

    return {
        "source": source,
        "source_type": source_type,
        "title": title,
        "raw_text": raw,
        "clean_text": pre["clean_text"],
        "sentences": pre["sentences"],
        "entities": pre["entities"],
        "lemmas": pre["lemmas"],
        "topics": topics,
        "entity_network": network,
        "metadata": {
            "word_count": len(raw.split()),
            "sentence_count": len(pre["sentences"]),
            "entity_count": len(pre["entities"]),
        },
    }
