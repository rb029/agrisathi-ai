"""AgriSathi AI - starter skeleton.

Runs with NO api keys (sample knowledge + sample prices).
Add GEMINI_API_KEY / GROQ_API_KEY in .env to switch on the AI models.
"""
import csv
import os
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
BASE = Path(__file__).parent
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def get_secret(name):
    # Streamlit Cloud secrets first, then .env / environment
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name)


# ---------- Router: rules first, AI only if needed ----------
def route(question, has_photo=False):
    q = question.lower()
    if has_photo:
        return "image"
    if any(w in q for w in ["price", "mandi", "rate", "bhav", "daam"]):
        return "price"
    if any(w in q for w in ["rain", "weather", "spray tomorrow", "barish", "mausam"]):
        return "weather"
    return "knowledge"


# ---------- Knowledge search (simple keyword RAG starter) ----------
def load_chunks():
    chunks = []
    for path in sorted((BASE / "knowledge").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for part in text.split("\n## "):
            part = part.strip()
            if part:
                chunks.append({"source": path.name, "text": part})
    return chunks


def search_knowledge(question, top_k=3):
    words = set(re.findall(r"[a-z]+", question.lower()))
    scored = []
    for chunk in load_chunks():
        score = len(words & set(re.findall(r"[a-z]+", chunk["text"].lower())))
        if score:
            scored.append((score, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]


# ---------- Sample price agent (replace with live data in Week 4) ----------
def sample_prices():
    path = BASE / "data" / "sample_prices.csv"
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------- Optional Gemini writer / vision ----------
def ask_gemini(prompt, image_bytes=None, image_type="image/jpeg"):
    key = get_secret("GEMINI_API_KEY")
    if not key:
        return None
    try:
        from google import genai
        from google.genai import types

        # 30-second timeout so a busy model never hangs the app forever
        client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=30000),
        )
        contents = [prompt]
        if image_bytes:
            contents.append(types.Part.from_bytes(data=image_bytes, mime_type=image_type))
        # If the main model is busy (503), fall back to the lighter model
        last_error = None
        for model in [GEMINI_MODEL, "gemini-3.5-flash-lite"]:
            try:
                response = client.models.generate_content(model=model, contents=contents)
                return response.text
            except Exception as e:
                # Busy, slow or failed: try the lighter model next
                last_error = e
                continue
        return f"(Gemini call failed: {last_error})"
    except Exception as e:  # keep the demo alive if the API fails
        return f"(Gemini call failed: {e})"


def transcribe_voice(audio_bytes):
    """Voice -> text with Groq Whisper (free tier). Hindi + English."""
    key = get_secret("GROQ_API_KEY")
    if not key:
        return None, "Add GROQ_API_KEY in .env to use voice."
    try:
        from groq import Groq

        client = Groq(api_key=key)
        result = client.audio.transcriptions.create(
            file=("voice.wav", audio_bytes),
            model="whisper-large-v3-turbo",
        )
        return result.text, None
    except Exception as e:
        return None, f"Voice failed: {e}"


def answer_question(question, photo=None):
    intent = route(question, has_photo=photo is not None)

    if intent == "price":
        rows = sample_prices()
        lines = [f"- {r['crop']} at {r['mandi']}: Rs {r['price_per_quintal']}/quintal ({r['date']})" for r in rows]
        return "Sample mandi prices (demo data, not live):\n" + "\n".join(lines), intent, []

    if intent == "weather":
        return ("Weather agent is Week 4. For now: check tomorrow's forecast before spraying; "
                "avoid spraying if rain is expected within 24 hours."), intent, []

    chunks = search_knowledge(question)
    context = "\n\n".join(c["text"] for c in chunks)
    sources = sorted({c["source"] for c in chunks})

    prompt = (
        "You are AgriSathi, a farming helper for Indian farmers. "
        "Answer in simple language, in the same language as the question. "
        "Use only the knowledge below. If it does not answer the question, say so. "
        "Never invent a pesticide dose; tell the farmer to follow the product label "
        "and local agriculture officer's advice.\n\n"
        f"Knowledge:\n{context}\n\nQuestion: {question}"
    )
    if photo is not None:
        prompt += "\nThe farmer also uploaded a crop photo. Describe visible symptoms and likely cause."

    ai_answer = ask_gemini(
        prompt,
        image_bytes=photo.getvalue() if photo else None,
        image_type=photo.type if photo else "image/jpeg",
    )
    if ai_answer:
        return ai_answer, intent, sources
    if chunks:
        return ("(No API key yet - showing the closest knowledge found)\n\n" + chunks[0]["text"]), intent, sources
    return "I don't have this in my knowledge base yet. Add a document in the knowledge folder.", intent, sources


# ---------- UI ----------
st.set_page_config(page_title="AgriSathi AI", page_icon="🌱")
st.title("🌱 AgriSathi AI")
st.caption("Multimodal Agentic RAG for Farmers - starter version")

question = st.text_input("Ask a farming question", placeholder="My tomato leaves have yellow spots. What should I do?")
voice = st.audio_input("Or ask by voice (Hindi or English)")
photo = st.file_uploader("Or upload a crop photo", type=["jpg", "jpeg", "png"])

if st.button("Ask AgriSathi", type="primary") and (question or photo or voice):
    if voice is not None and not question:
        with st.spinner("Listening..."):
            transcript, error = transcribe_voice(voice.getvalue())
        if error:
            st.error(error)
            st.stop()
        question = transcript
        st.info(f"You asked: {question}")
    with st.spinner("Thinking..."):
        answer, intent, sources = answer_question(question or "What is wrong with this crop?", photo)
    st.write(answer)
    st.caption(f"Route used: {intent}")
    if sources:
        st.caption("Sources: " + ", ".join(sources))
    st.info("Safety: follow the product label and your local agriculture officer's advice for any chemical use.")
