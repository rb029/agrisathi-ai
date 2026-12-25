# AgriSathi AI — Multimodal Agentic RAG for Farmers

A farmer asks by text, voice, or a crop photo. A router sends the question to
the right agent (knowledge search, image, weather, mandi price), and the answer
comes back in simple language with sources.

## Run locally (Windows)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

It runs with no API keys (sample knowledge + sample prices).
For AI answers, copy `.env.example` to `.env` and add free keys from
Google AI Studio and Groq Console. Never commit `.env`.

## Deploy free

1. Push this folder to a GitHub repo.
2. Go to share.streamlit.io, sign in with GitHub, pick the repo and `app.py`.
3. In app settings → Secrets, add `GEMINI_API_KEY` and `GROQ_API_KEY`.
4. Deploy and test the public link on a phone.

Cloud mode uses APIs only. Local/offline models (Ollama, bge-m3,
faster-whisper, Piper) are in `requirements-local.txt` for the laptop version.

## Status

Starter skeleton: rule router, keyword knowledge search, sample prices,
optional Gemini answer + photo. Next: real embeddings (RAG), voice,
weather and live price agents. See the project plan.
