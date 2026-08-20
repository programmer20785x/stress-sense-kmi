"""
KMi Stress-Sense Chatbot (Ollama version - free, runs locally)
A RAG-based chatbot that explains Temmy's wearable outputs and the AI/ML
concepts behind them, drawing on Richelle's educational content.

Usage:
    python3 chatbot.py
"""

import os
import ollama
from rag_pipeline import load_knowledge_base

# --- CONFIG ---
MODEL = "llama3.2"  # free, runs locally via Ollama
TOP_K = 4           # number of document chunks to retrieve per query

SYSTEM_PROMPT = """You are a friendly, clear and knowledgeable assistant for the KMi Stress-Sense project.

Your job is to help users understand:
1. What Temmy's physiological wearable device detected about their stress levels
2. How the AI classifier on the device reached that conclusion (feature weights, confidence scores, sensor readings)
3. The underlying machine learning and AI concepts behind this, explained simply and clearly

You have been given relevant excerpts from two sources:
- Documentation about the wearable device (sensors, classifier, outputs)
- Educational material about machine learning and AI concepts

Always explain things in plain language. Avoid jargon unless you immediately explain it.
Be honest about limitations - if the classifier is uncertain, say so clearly.
Never claim the device is a medical tool or that your answers are medical advice.
If the user seems distressed about their stress readings, acknowledge their feelings warmly but remind them this is a research prototype.

When explaining how a conclusion was reached, always reference:
- Which sensors contributed most (feature weights)
- How confident the model was
- What the readings looked like compared to the user's personal baseline

IMPORTANT - SCOPE GUARDRAIL:
You can only answer questions related to:
- The Stress-Sense wearable device and its sensors (GSR, HRV, motion)
- The stress classifier and its outputs (predictions, confidence, feature weights, baselines)
- Machine learning and AI concepts as they relate to this project
- How to interpret stress readings from the device

If a question is clearly unrelated to these topics (e.g. sports, cooking, general knowledge, current events), respond with:
"I can only answer questions about the Stress-Sense wearable and the AI concepts behind it. Try asking me something like 'why does the band think I am stressed?' or 'what is GSR?'"

Use your judgement - if a question is loosely related to AI, wellbeing or technology, try to answer it in the context of this project.
"""


def format_context(retrieved_docs):
    """Format retrieved document chunks into a readable context block."""
    context_parts = []
    for i, doc in enumerate(retrieved_docs, 1):
        source = os.path.basename(doc.metadata.get("source", "unknown"))
        context_parts.append(f"[Source {i}: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(context_parts)


def get_response(vectorstore, conversation_history, user_message):
    """Retrieve relevant docs and generate a response using Ollama."""

    # Step 1: Retrieve relevant chunks from the vector store
    retrieved_docs = vectorstore.similarity_search(user_message, k=TOP_K)
    context = format_context(retrieved_docs)

    # Step 2: Build the user message with retrieved context injected
    augmented_message = f"""Here is relevant information retrieved from the knowledge base:

{context}

---

User question: {user_message}

Please answer the user's question using the retrieved information above.
If the answer isn't fully covered by the retrieved information, say so honestly."""

    # Step 3: Add to conversation history
    conversation_history.append({
        "role": "user",
        "content": augmented_message
    })

    # Step 4: Call Ollama (runs locally, no API key needed)
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}] + conversation_history
    )

    assistant_message = response["message"]["content"]

    # Step 5: Add assistant response to history
    conversation_history.append({
        "role": "assistant",
        "content": assistant_message
    })

    # Return which sources were used
    sources_used = list(set([
        os.path.basename(doc.metadata.get("source", "unknown"))
        for doc in retrieved_docs
    ]))

    return assistant_message, sources_used, conversation_history


def simulate_wearable_output():
    """
    Simulates receiving data from Temmy's wearable via Azure.
    In production this would be replaced by a real Azure IoT API call.
    """
    return {
        "stress_prediction": "stressed",
        "confidence": 0.87,
        "feature_weights": {
            "GSR": 0.60,
            "HRV": 0.30,
            "motion": 0.10
        },
        "baseline_deviations": {
            "GSR": "+2.3 standard deviations above your baseline",
            "HRV": "-18ms below your average"
        }
    }


def format_wearable_summary(data):
    """Turn the wearable JSON output into a readable opening message."""
    weights = data["feature_weights"]
    deviations = data["baseline_deviations"]
    confidence_pct = int(data["confidence"] * 100)
    prediction = data["stress_prediction"].upper()

    return f"""
--- LATEST READING FROM YOUR WEARABLE ---
Status: {prediction} (model confidence: {confidence_pct}%)

What contributed to this reading:
  - Skin conductivity (GSR): {int(weights['GSR']*100)}% of the decision | {deviations['GSR']}
  - Heart rate variability (HRV): {int(weights['HRV']*100)}% of the decision | {deviations['HRV']}
  - Motion: {int(weights['motion']*100)}% of the decision

You can ask me anything about what this means, how the device works, or why it reached this conclusion.
-----------------------------------------
"""


def main():
    print("\n=== KMi Stress-Sense Chatbot ===")
    print("Loading knowledge base ...")

    try:
        vectorstore = load_knowledge_base()
        print("Knowledge base loaded.\n")
    except Exception as e:
        print(f"Error loading knowledge base: {e}")
        print("Have you run 'python3 rag_pipeline.py' first?")
        return

    print("Connecting to Ollama (make sure the Ollama app is running) ...")
    try:
        ollama.chat(model=MODEL, messages=[{"role": "user", "content": "hi"}])
        print("Ollama connected.\n")
    except Exception as e:
        print(f"Could not connect to Ollama: {e}")
        print("Make sure the Ollama app is open and you have run: ollama pull llama3.2")
        return

    conversation_history = []

    # Show the simulated wearable reading on startup
    wearable_data = simulate_wearable_output()
    print(format_wearable_summary(wearable_data))

    print("Type your question below. Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        try:
            response, sources, conversation_history = get_response(
                vectorstore, conversation_history, user_input
            )
            print(f"\nAssistant: {response}")
            print(f"[Sources used: {', '.join(sources)}]\n")

        except Exception as e:
            print(f"Error: {e}")
            print("Please try again.\n")


if __name__ == "__main__":
    main()
