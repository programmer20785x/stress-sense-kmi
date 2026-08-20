# KMi Stress-Sense RAG Chatbot
**Timi Banjo | KMi Summer Scholarship 2026 | Research Stream 2**

A RAG (Retrieval Augmented Generation) chatbot that explains Temmy's wearable stress detection outputs in plain language, drawing on Richelle's educational ML content as its knowledge base.

---

## How it works

```
User question
     ↓
ChromaDB searches for relevant document chunks (Temmy's docs + Richelle's ML explainer)
     ↓
Relevant chunks retrieved and injected into prompt
     ↓
Claude generates a grounded, plain-language explanation
     ↓
Response shown to user (with sources cited)
```

---

## Setup (do this once)

### Step 1: Get your Anthropic API key
1. Go to https://console.anthropic.com
2. Sign up / log in
3. Go to "API Keys" in the left sidebar
4. Click "Create Key", copy it, save it somewhere safe

### Step 2: Install dependencies
Open a terminal in this folder and run:
```bash
pip install -r requirements.txt
```
Note: The first time you run this, it downloads the embedding model (~80MB). This is normal.

### Step 3: Set your API key
On Mac/Linux:
```bash
export ANTHROPIC_API_KEY="your-key-here"
```
On Windows:
```bash
set ANTHROPIC_API_KEY=your-key-here
```
Or open chatbot.py and replace `YOUR_API_KEY_HERE` with your actual key.

### Step 4: Build the knowledge base
Run this once (and again whenever you update the documents):
```bash
python rag_pipeline.py
```

### Step 5: Start the chatbot
```bash
python chatbot.py
```

---

## Updating the knowledge base

When you get real content from Richelle and Temmy:
1. Replace the text in `documents/temmy_wearable.txt` with Temmy's actual sensor/classifier documentation
2. Replace the text in `documents/richelle_ml_explainer.txt` with Richelle's actual website content
3. Run `python rag_pipeline.py` again to rebuild the vector store
4. Run `python chatbot.py` as normal

You can also add new .txt files to the documents/ folder and they will be included automatically.

---

## Example questions the chatbot can answer

- "Why does the band think I'm stressed?"
- "What is GSR and why does it matter?"
- "How confident is the model in this reading?"
- "What is heart rate variability?"
- "How did the AI learn to detect stress?"
- "What are the limitations of this device?"
- "Can I trust this reading?"
- "What is a classifier?"

---

## Project structure

```
kmi_rag/
├── documents/
│   ├── temmy_wearable.txt        ← Temmy's device documentation (replace with real content)
│   └── richelle_ml_explainer.txt ← Richelle's ML education content (replace with real content)
├── chroma_db/                    ← Auto-generated vector store (created by rag_pipeline.py)
├── rag_pipeline.py               ← Builds and loads the ChromaDB knowledge base
├── chatbot.py                    ← Main chatbot interface
├── requirements.txt              ← Python dependencies
└── README.md                     ← This file
```

---

## Architecture notes (for your final report)

- **Embedding model:** all-MiniLM-L6-v2 (runs locally, no API cost, 80MB)
- **Vector store:** ChromaDB (local, persistent)
- **Language model:** Claude Haiku via Anthropic API
- **Retrieval:** top-4 most semantically similar chunks per query
- **Context window:** retrieved chunks injected into each prompt alongside conversation history
- **Multi-turn:** conversation history maintained across turns so follow-up questions work naturally
- **Source transparency:** every response shows which documents were retrieved (important for explainability)
