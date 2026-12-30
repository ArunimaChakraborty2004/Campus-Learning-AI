# Campus Learning AI — Gen AI CIA 3

A unified single-file Streamlit application (`app.py`) implementing four Generative AI study modules in dark mode, with support for **Gemini API** (`gemini-3.5-flash-lite`, `imagen-3.0-generate-002`) and a built-in **Demo / Offline Mode** when no API key is provided.

## Modules
1. **Module 1 — Summary & Quiz Generator**: Upload `.txt`, `.md`, or `.pdf` study notes to generate structured summaries and an interactive MCQ quiz with instant scoring and explanations.
2. **Module 2 — End-Sem Question Paper Predictor**: Predicts Part A (2-mark), Part B (5-mark), and Part C (10-mark) exam questions tagged with probability levels.
3. **Module 3 — Infographic Image Generation**: Generates a downloadable PNG infographic summarizing key concepts from the uploaded material.
4. **Module 4 — Video Generation (Trailer)**: Synthesizes a playable and downloadable WebM trailer video (`study_trailer.webm`) with cross-fade transitions, slide cards, and progress bar.

## Setup & Run
```powershell
pip install -r requirements.txt
streamlit run app.py
```

## Optional: Gemini API Key
Enter your Gemini API key in the sidebar (or set the `GEMINI_API_KEY` environment variable) to enable live LLM/Imagen generation. Leave it blank to run in Demo Mode.
