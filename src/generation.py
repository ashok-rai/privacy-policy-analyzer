"""Part C: FLAN-T5 prompt building and answer generation."""

from typing import List, Dict, Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def load_generator():
    """Load FLAN-T5 tokenizer and model."""
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return tokenizer, model, device


def generate_answer(tokenizer, model, device: str, prompt: str, max_new_tokens: int = 200) -> str:
    """Generate an answer from a prompt using FLAN-T5."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=4)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def build_prompt(question: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
    """Build an augmented prompt from retrieved chunks."""
    context = "\n\n".join(
        [f"[chunk {c['chunk_id']}]\n{c['text']}" for c in retrieved_chunks]
    )
    prompt = f"""You are a helpful assistant that explains privacy policies.
Answer the question using ONLY the context below.
If the answer is not in the context, say "I cannot find this in the policy."

Context:
{context}

Question: {question}
Answer:"""
    return prompt


def rag_answer(
    question: str,
    index_data: Dict[str, Any],
    embedding_model,
    tokenizer,
    model,
    device: str,
    retriever_name: str = "hybrid",
    top_k: int = 3,
) -> tuple[str, List[Dict[str, Any]]]:
    """Full RAG: retrieve -> prompt -> generate."""
    from .retrieval import retrieve_dense, retrieve_tfidf, retrieve_hybrid

    if retriever_name == "dense":
        retrieved = retrieve_dense(question, index_data, embedding_model, top_k)
    elif retriever_name == "tfidf":
        retrieved = retrieve_tfidf(question, index_data, top_k)
    else:
        retrieved = retrieve_hybrid(question, index_data, embedding_model, top_k)

    prompt = build_prompt(question, retrieved)
    answer = generate_answer(tokenizer, model, device, prompt)
    return answer, retrieved


def no_retrieval_answer(
    question: str, tokenizer, model, device: str
) -> str:
    """Baseline: answer without any retrieval context."""
    prompt = f"Answer this question about a privacy policy.\nQuestion: {question}\nAnswer:"
    return generate_answer(tokenizer, model, device, prompt)
