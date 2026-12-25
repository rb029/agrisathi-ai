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


# ---------- Knowledge search (real RAG: Gemini embeddings) ----------
EMBED_MODEL = "gemini-embedding-001"


def embed_texts(texts, task_type):
    """Text -> vectors with Gemini embeddings. Returns None if unavailable."""
    key = get_secret("GEMINI_API_KEY")
    if not key:
        return None
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=30000),
        )
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=768,
            ),
        )
        return [e.values for e in result.embeddings]
    except Exception:
        return None


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if not norm_a or not norm_b:
        return 0.0
    return dot / (norm_a * norm_b)


@st.cache_resource
def chunk_vectors():
    """Embed every knowledge chunk once, then reuse for all questions."""
    chunks = load_chunks()
    vectors = embed_texts([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    return chunks, vectors


def semantic_search(question, top_k=3):
    chunks, vectors = chunk_vectors()
    if not vectors:
        return None
    query_vectors = embed_texts([question], "RETRIEVAL_QUERY")
    if not query_vectors:
        return None
    scored = sorted(
        ((cosine(query_vectors[0], v), c) for v, c in zip(vectors, chunks)),
        key=lambda x: x[0],
        reverse=True,
    )
    return [c for score, c in scored[:top_k] if score > 0.3]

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
    # Real RAG first: meaning-based search. Keyword search is the backup.
    semantic = semantic_search(question, top_k=top_k)
    if semantic is not None:
        return semantic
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


def get_weather(city):
    """Live weather from Open-Meteo (free, no API key needed)."""
    import requests

    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "country_code": "IN"},
            timeout=15,
        ).json()
        results = geo.get("results") or []
        if not results:
            return f"Could not find city '{city}'. Check the spelling."
        place = results[0]
        forecast = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,precipitation",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max",
                "forecast_days": 3,
                "timezone": "Asia/Kolkata",
            },
            timeout=15,
        ).json()
        current = forecast["current"]
        daily = forecast["daily"]
        lines = [
            f"Weather for {place['name']}, {place.get('admin1', '')}:",
            f"Now: {current['temperature_2m']}°C, humidity {current['relative_humidity_2m']}%",
        ]
        labels = ["Today", "Tomorrow", "Day after"]
        for i in range(3):
            lines.append(
                f"- {labels[i]} ({daily['time'][i]}): "
                f"{daily['temperature_2m_min'][i]}-{daily['temperature_2m_max'][i]}°C, "
                f"rain chance {daily['precipitation_probability_max'][i]}%, "
                f"rain {daily['precipitation_sum'][i]} mm"
            )
        rain_tomorrow = daily["precipitation_probability_max"][1] or 0
        if rain_tomorrow >= 50:
            lines.append("Advice: rain likely tomorrow. Avoid spraying; it will wash off.")
        else:
            lines.append("Advice: no heavy rain expected tomorrow. Spraying is okay in calm morning/evening hours.")
        return "\n".join(lines)
    except Exception as e:
        return f"Weather failed: {e}"


CROPS = ["tomato", "potato", "onion", "wheat", "paddy", "rice", "maize",
         "soybean", "cotton", "mustard", "chilli", "garlic", "banana"]


def live_mandi_prices(question):
    """Today's mandi prices from data.gov.in Agmarknet (free API key)."""
    key = get_secret("DATA_GOV_API_KEY")
    if not key:
        return "Live prices: DATA_GOV_API_KEY not found in secrets."
    import requests

    crop = next((c for c in CROPS if c in question.lower()), "Tomato")
    try:
        # Govt API is slow: wait up to 60s and retry once
        data = None
        last_error = None
        for _ in range(2):
            try:
                data = requests.get(
                    "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070",
                    params={
                        "api-key": key,
                        "format": "json",
                        "limit": 10,
                        "filters[commodity]": crop.title(),
                    },
                    timeout=60,
                ).json()
                break
            except Exception as e:
                last_error = e
        if data is None:
            return None  # govt server down: caller shows sample prices
        if data.get("status") == "error" or "records" not in data:
            return f"Live prices failed: {str(data)[:300]}"
        records = data.get("records") or []
        if not records:
            return f"No live {crop} prices reported today. Try another crop."
        lines = [f"Live {crop.title()} mandi prices (Agmarknet, Govt of India):"]
        for r in records[:8]:
            lines.append(
                f"- {r.get('market')}, {r.get('district')}, {r.get('state')}: "
                f"Rs {r.get('modal_price')}/quintal "
                f"(min {r.get('min_price')}, max {r.get('max_price')}, {r.get('arrival_date')})"
            )
        lines.append("Confirm at your mandi before selling.")
        return "\n".join(lines)
    except Exception as e:
        return f"Live prices failed: {e}"


def speak_answer(text):
    """Answer -> voice with gTTS (free). Hindi if the answer is in Hindi."""
    try:
        import io

        from gtts import gTTS

        clean = re.sub(r"[*#`]", "", text)[:1200]
        lang = "hi" if re.search(r"[ऀ-ॿ]", clean) else "en"
        buffer = io.BytesIO()
        gTTS(text=clean, lang=lang).write_to_fp(buffer)
        return buffer.getvalue()
    except Exception:
        return None


def answer_question(question, photo=None, city=""):
    intent = route(question, has_photo=photo is not None)

    if intent == "price":
        live = live_mandi_prices(question)
        if live:
            return live, intent, []
        rows = sample_prices()
        lines = [f"- {r['crop']} at {r['mandi']}: Rs {r['price_per_quintal']}/quintal ({r['date']})" for r in rows]
        return ("Live mandi server is not responding right now, showing sample prices (demo data):\n"
                + "\n".join(lines)), intent, []

    if intent == "weather":
        if not city.strip():
            return "Type your city/village name in the city box above, then ask again.", intent, []
        return get_weather(city.strip()), intent, []

    # Photo route: first let Gemini SEE the crop, then search knowledge
    # using what it saw (crop name + symptoms), not just the typed question.
    photo_description = ""
    if photo is not None:
        photo_description = ask_gemini(
            "Look at this crop photo. In 2-3 short lines, name the crop and "
            "describe visible symptoms (leaf colour, spots, drying, insects). "
            "Only describe what you see, do not give advice yet.",
            image_bytes=photo.getvalue(),
            image_type=photo.type,
        ) or ""

    search_text = (question + " " + photo_description).strip()
    chunks = search_knowledge(search_text)
    context = "\n\n".join(c["text"] for c in chunks)
    sources = sorted({c["source"] for c in chunks})

    prompt = (
        "You are AgriSathi, a farming helper for Indian farmers. "
        "Answer in simple language, in the same language as the question. "
        "Use the knowledge below for advice. "
        "Never invent a pesticide dose; tell the farmer to follow the product label "
        "and local agriculture officer's advice.\n\n"
        f"Knowledge:\n{context}\n\nQuestion: {question}"
    )
    if photo is not None:
        prompt += (
            f"\nThe farmer uploaded a crop photo. What the photo shows: {photo_description}\n"
            "Start by telling the farmer what crop and symptoms you see in the photo. "
            "Then give advice from the knowledge if it matches. If the knowledge does "
            "not cover this crop or problem, still describe the symptoms and likely "
            "cause carefully, say the knowledge base does not cover it yet, and advise "
            "confirming with the local agriculture officer."
        )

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

city = st.text_input("Your city / village (for weather)", placeholder="e.g. Ludhiana")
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
        answer, intent, sources = answer_question(question or "What is wrong with this crop?", photo, city)
    st.write(answer)
    audio = speak_answer(answer)
    if audio:
        st.audio(audio, format="audio/mp3", autoplay=True)
    st.caption(f"Route used: {intent}")
    if sources:
        st.caption("Sources: " + ", ".join(sources))
    st.info("Safety: follow the product label and your local agriculture officer's advice for any chemical use.")
