"""
KMi RAG Pipeline - zero download version for Render free tier
Uses TF-IDF keyword search instead of neural embeddings.
No model downloads, minimal memory usage.
"""

import os
import json
import math
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCUMENTS_DIR = "./documents"
DB_PATH = "./simple_db.json"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def tokenize(text):
    """Simple tokenizer - lowercase and split on non-alphanumeric."""
    import re
    return re.findall(r'[a-z0-9]+', text.lower())


def build_knowledge_base():
    print("Loading documents...")
    loader = DirectoryLoader(
        DOCUMENTS_DIR,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    docs = loader.load()
    print(f"  Loaded {len(docs)} document(s).")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)
    print(f"  Created {len(chunks)} chunks.")

    # Build TF-IDF index
    corpus = []
    for chunk in chunks:
        source = os.path.basename(chunk.metadata.get("source", "unknown"))
        corpus.append({
            "content": chunk.page_content,
            "source": source,
            "tokens": tokenize(chunk.page_content)
        })

    # Compute IDF
    N = len(corpus)
    df = {}
    for doc in corpus:
        for token in set(doc["tokens"]):
            df[token] = df.get(token, 0) + 1
    idf = {token: math.log(N / (freq + 1)) for token, freq in df.items()}

    db = {"corpus": corpus, "idf": idf}
    with open(DB_PATH, "w") as f:
        json.dump(db, f)

    print(f"  Saved to {DB_PATH}")
    print("Knowledge base built successfully.")
    return db


def load_knowledge_base():
    with open(DB_PATH, "r") as f:
        return json.load(f)


def similarity_search(db, query, k=4):
    """TF-IDF similarity search."""
    query_tokens = tokenize(query)
    idf = db["idf"]
    corpus = db["corpus"]

    scores = []
    for i, doc in enumerate(corpus):
        doc_tokens = doc["tokens"]
        doc_len = len(doc_tokens)
        if doc_len == 0:
            scores.append(0)
            continue

        tf = {}
        for token in doc_tokens:
            tf[token] = tf.get(token, 0) + 1

        score = 0
        for token in query_tokens:
            if token in tf:
                score += (tf[token] / doc_len) * idf.get(token, 0)
        scores.append(score)

    # Get top k
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
    results = []
    for idx, score in ranked:
        results.append({
            "content": corpus[idx]["content"],
            "metadata": {"source": corpus[idx]["source"]}
        })
    return results


if __name__ == "__main__":
    build_knowledge_base()
