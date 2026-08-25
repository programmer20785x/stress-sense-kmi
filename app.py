"""
KMi Stress-Sense Web App
Flask server serving the chat interface and handling RAG queries.
Integrated with Azure IoT for live wearable readings, with automatic
fallback to simulated data if live data is not available yet.
"""

import os
from flask import Flask, render_template, request, jsonify
from groq import Groq
from rag_pipeline import load_knowledge_base, similarity_search
from azure_integration import get_reading

app = Flask(__name__)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "YOUR_GROQ_API_KEY_HERE")
MODEL = "openai/gpt-oss-20b"
TOP_K = 4

client = Groq(api_key=GROQ_API_KEY)

print("Loading knowledge base...")
collection = load_knowledge_base()
print("Knowledge base loaded.")

SYSTEM_PROMPT = """You are a friendly, clear and knowledgeable assistant for the KMi Stress-Sense project.

Your job is to help users understand:
1. What Temmy's physiological wearable device detected about their stress levels
2. How the AI classifier on the device reached that conclusion (feature weights, confidence scores, sensor readings)
3. The underlying machine learning and AI concepts behind this, explained simply and clearly

Always explain things in plain language. Avoid jargon unless you immediately explain it.
Be honest about limitations - if the classifier is uncertain, say so clearly.
Never claim the device is a medical tool or that your answers are medical advice.

When explaining how a conclusion was reached, always reference:
- Which sensors contributed most (feature weights)
- How confident the model was
- What the readings looked like compared to the user's personal baseline

SCOPE GUARDRAIL:
Only answer questions related to the Stress-Sense wearable, its sensors, the stress classifier, machine learning concepts related to this project, or how to interpret stress readings.

If a question is clearly unrelated, respond with:
"I can only answer questions about the Stress-Sense wearable and the AI concepts behind it. Try asking something like 'why does the band think I am stressed?' or 'what is GSR?'"
"""

SIMULATED_READING = {
    "stress_prediction": "stressed",
    "confidence": 87,
    "sensors": [
        {"name": "Skin Conductivity (GSR)", "contribution": 60, "deviation": "+2.3 SD above baseline"},
        {"name": "Heart Rate Variability (HRV)", "contribution": 30, "deviation": "-18ms below average"},
        {"name": "Motion", "contribution": 10, "deviation": "Within normal range"},
    ],
    "source": "simulated"
}

conversation_history = []


def safe_get_reading():
    """Get reading with hard fallback to simulated data."""
    try:
        reading = get_reading()
        if (not reading
                or not reading.get("stress_prediction")
                or reading.get("stress_prediction") == "unknown"
                or reading.get("confidence", 0) == 0):
            return SIMULATED_READING
        return reading
    except Exception as e:
        print(f"Error getting reading, using simulated: {e}")
        return SIMULATED_READING


@app.route("/")
def index():
    global conversation_history
    conversation_history = []
    reading = safe_get_reading()
    return render_template("index.html", reading=reading)


@app.route("/chat", methods=["POST"])
def chat():
    global conversation_history
    user_message = request.json.get("message", "").strip()
    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    retrieved_docs = similarity_search(collection, user_message, k=TOP_K)
    context = "\n\n---\n\n".join([
        f"[Source: {os.path.basename(d['metadata'].get('source', 'unknown'))}]\n{d['content']}"
        for d in retrieved_docs
    ])
    sources = list(set([
        os.path.basename(d['metadata'].get('source', 'unknown'))
        for d in retrieved_docs
    ]))

    augmented_message = f"""Relevant information from knowledge base:

{context}

---

User question: {user_message}

Answer using the retrieved information above. If not covered, say so honestly."""

    conversation_history.append({"role": "user", "content": augmented_message})

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}] + conversation_history,
        max_tokens=1000,
        temperature=0.7
    )

    assistant_message = response.choices[0].message.content
    conversation_history.append({"role": "assistant", "content": assistant_message})

    return jsonify({"response": assistant_message, "sources": sources})


@app.route("/reading")
def reading():
    """Endpoint to fetch the latest wearable reading."""
    return jsonify(safe_get_reading())


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
