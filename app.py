import io
import json
import os
import re
import tempfile
import textwrap
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

try:
    from pypdf import PdfReader
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False


# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Campus Learning AI — Gen AI CIA 3",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #f1f5f9;
    }
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%);
        padding: 1.75rem 2.25rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        border: 1px solid #1e40af;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2.1rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .main-header p {
        margin: 0.45rem 0 0 0;
        opacity: 0.9;
        font-size: 1rem;
    }
    .stat-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 0.9rem 1.2rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
        text-align: center;
    }
    .stat-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #60a5fa;
    }
    .stat-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #111827;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #1f2937;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
        color: #cbd5e1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helper Functions: Text Extraction & Gemini Client
# ---------------------------------------------------------------------------
SAMPLE_NOTES = """Unit 3: Transformers and Attention Mechanisms
1. Self-Attention: Allows a model to weigh the importance of different words in a sequence relative to each other. Query (Q), Key (K), and Value (V) matrices are computed from input embeddings.
2. Scaled Dot-Product Attention: Attention(Q, K, V) = softmax((Q * K^T) / sqrt(d_k)) * V. Scaling by sqrt(d_k) prevents vanishing gradients in softmax for large dimensions.
3. Multi-Head Attention: Runs multiple attention heads in parallel to capture different syntactic and semantic relationships simultaneously.
4. Positional Encoding: Since Transformers have no recurrence, sine and cosine functions of different frequencies are added to input embeddings to inject token order.
5. Encoder-Decoder Architecture: The encoder maps input sequences to continuous representations; the decoder generates output tokens auto-regressively using masked self-attention and cross-attention.
6. Applications: Large Language Models (GPT, Gemini), machine translation, document summarization, and vision transformers (ViT).
"""


def extract_text_from_upload(uploaded_file) -> str:
    """Extract plain text from .txt, .md, or .pdf uploads."""
    if uploaded_file is None:
        return ""
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.read()
    if name.endswith((".txt", ".md", ".csv")):
        return raw_bytes.decode("utf-8", errors="replace")
    if name.endswith(".pdf"):
        if not PYPDF_AVAILABLE:
            st.warning("`pypdf` is not installed. Please paste text or upload a `.txt`/`.md` file.")
            return ""
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    return raw_bytes.decode("utf-8", errors="replace")


def get_genai_client(api_key: str):
    if not GENAI_AVAILABLE or not api_key.strip():
        return None
    return genai.Client(api_key=api_key.strip())


def call_gemini_text(client, prompt: str) -> Optional[str]:
    """Call Gemini 3.5 Flash-Lite for text generation."""
    if client is None:
        return None
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        return response.text
    except Exception as exc:
        st.error(f"Gemini API error: {exc}")
        return None


# ---------------------------------------------------------------------------
# Offline / Fallback Generators (so the app works even without an API key)
# ---------------------------------------------------------------------------
def fallback_summary_and_quiz(text: str) -> Dict[str, Any]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    title = lines[0][:80] if lines else "Uploaded Study Material"
    content_lines = [ln for ln in lines[1:] if len(ln) > 15]
    if not content_lines:
        content_lines = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 20]

    bullets = content_lines[:6] if content_lines else [text[:180]]
    summary_md = f"### 📌 Topic: {title}\n\n**Key Takeaways:**\n" + "\n".join(
        f"- {b}" for b in bullets
    )

    # Extract (concept, explanation) pairs from lines like "1. Self-Attention: Allows..."
    pairs = []
    for ln in content_lines:
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", ln)
        if ":" in cleaned:
            term, desc = cleaned.split(":", 1)
            if len(term.strip()) >= 3 and len(desc.strip()) >= 10:
                pairs.append((term.strip(), desc.strip()))

    quiz = []
    # Build up to 5-6 specific questions from parsed concepts
    for i, (term, desc) in enumerate(pairs[:6]):
        other_descs = [d for j, (_, d) in enumerate(pairs) if j != i]
        distractors = (other_descs + [
            "A hardware-level memory allocation protocol unrelated to this topic.",
            "A deprecated sorting algorithm used only in legacy compilers.",
            "An operating system kernel scheduling policy.",
        ])[:3]
        options = [desc] + distractors
        # Deterministic rotation so the correct answer isn't always option A
        shift = i % 4
        rotated = options[-shift:] + options[:-shift] if shift else options
        ans_idx = rotated.index(desc)
        quiz.append(
            {
                "question": f"According to the notes, which statement accurately describes '{term}'?",
                "options": rotated,
                "answer_index": ans_idx,
                "explanation": f"In the notes, {term} is defined as: {desc}",
            }
        )

    # Pad to at least 5 questions if fewer than 5 colon-separated concepts were found
    idx_pad = 0
    while len(quiz) < 5 and idx_pad < len(content_lines):
        stmt = re.sub(r"^\d+[\.\)]\s*", "", content_lines[idx_pad])
        if not any(stmt in q["explanation"] for q in quiz):
            options = [
                stmt,
                "This concept is explicitly excluded from the uploaded unit.",
                "It refers only to manual data entry without automation.",
                "None of the concepts in the uploaded material support this.",
            ]
            shift = len(quiz) % 4
            rotated = options[-shift:] + options[:-shift] if shift else options
            quiz.append(
                {
                    "question": f"Which of the following is a key point covered under '{title}'?",
                    "options": rotated,
                    "answer_index": rotated.index(stmt),
                    "explanation": f"Directly stated in the notes: {stmt}",
                }
            )
        idx_pad += 1

    return {"summary": summary_md, "quiz": quiz}


EXAM_PATTERNS = {
    # (part, marks per question, questions set, questions to answer)
    "100 Marks (Part A/B/C)": [("A", 2, 10, 10), ("B", 5, 8, 6), ("C", 10, 7, 5)],
    "50 Marks (Mid/End Sem)": [("A", 2, 5, 5), ("B", 5, 6, 4), ("C", 10, 3, 2)],
}


def describe_pattern(pattern: str) -> str:
    return "\n".join(
        f"Part {part}: set exactly {n} questions of {marks} marks each; "
        f"students answer {k} (= {marks * k} marks)."
        for part, marks, n, k in EXAM_PATTERNS[pattern]
    )


def fallback_exam_predictor(text: str, subject: str, pattern: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    topics = []
    for ln in lines[1:]:
        term = re.sub(r"^\d+[\.\)]\s*", "", ln).split(":")[0].strip()
        if 3 <= len(term) <= 70:
            topics.append(term)
    topics = topics or [lines[0][:60] if lines else subject]
    stems = {
        "A": ["Define {t}.", "State the purpose of {t}."],
        "B": ["Explain {t} with a suitable example.", "Discuss the working of {t}."],
        "C": ["Discuss {t} in detail, covering its design and applications.",
              "Critically analyse the role of {t} in this unit."],
    }
    total = sum(marks * k for _, marks, _, k in EXAM_PATTERNS[pattern])
    out = [f"### Predicted Question Paper: {subject}", f"**Maximum Marks: {total}**"]
    number = 0
    for part, marks, n, k in EXAM_PATTERNS[pattern]:
        out.append(f"#### Part {part}: answer {k} of {n} ({k} x {marks} = {k * marks} marks)")
        rows = []
        for i in range(n):
            number += 1
            stem = stems[part][(i // len(topics)) % len(stems[part])]
            rows.append(f"**Q{number}.** " + stem.format(t=topics[i % len(topics)]))
        out.append("\n\n".join(rows))
    return "\n\n".join(out)


def pil_safe(value: str) -> str:
    """Replace characters that Pillow's default font draws as empty boxes."""
    table = {"\u2014": "-", "\u2013": "-", "\u2022": "|", "\u2018": "'", "\u2019": "'",
             "\u201c": '"', "\u201d": '"', "\u2192": "->", "\u221a": "sqrt"}
    for bad, good in table.items():
        value = value.replace(bad, good)
    return value


def render_fallback_infographic(text: str, title: str = "Campus Learning AI — Infographic") -> Image.Image:
    """Create a clean, compact, readable PNG infographic using Pillow."""
    width, height = 1200, 860
    img = Image.new("RGB", (width, height), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)

    # Header banner
    draw.rectangle([(0, 0), (width, 130)], fill=(30, 58, 138))
    font_title = ImageFont.load_default(size=32)
    font_sub = ImageFont.load_default(size=18)
    font_num = ImageFont.load_default(size=24)
    font_body = ImageFont.load_default(size=20)

    draw.text((40, 32), pil_safe(title)[:52], fill=(255, 255, 255), font=font_title)
    draw.text((40, 80), "VISUAL STUDY INFOGRAPHIC  |  CAMPUS LEARNING AI (GEN AI CIA-3)", fill=(191, 219, 254), font=font_sub)

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    points = [re.sub(r"^\d+[\.\)]\s*", "", ln) for ln in lines[1:6]] if len(lines) > 1 else lines[:5]
    if not points:
        points = ["Key Concept 1", "Key Concept 2", "Key Concept 3"]

    colors = [
        (59, 130, 246),
        (16, 185, 129),
        (139, 92, 246),
        (245, 158, 11),
        (236, 72, 153),
    ]

    y = 160
    box_h = 112
    for idx, pt in enumerate(points[:5]):
        accent = colors[idx % len(colors)]
        draw.rounded_rectangle([(40, y), (width - 40, y + box_h)], radius=14, fill=(30, 41, 59), outline=(51, 65, 85), width=2)
        draw.rounded_rectangle([(40, y), (56, y + box_h)], radius=6, fill=accent)
        draw.ellipse([(76, y + 30), (126, y + 80)], fill=accent)
        draw.text((94, y + 41), str(idx + 1), fill=(255, 255, 255), font=font_num)

        wrapped = textwrap.wrap(pil_safe(pt), width=78)[:3]
        text_y = y + 22
        for wline in wrapped:
            draw.text((150, text_y), wline, fill=(241, 245, 249), font=font_body)
            text_y += 26
        y += box_h + 18

    draw.rectangle([(0, height - 54), (width, height)], fill=(11, 17, 32))
    draw.text((40, height - 36), "Generated by Campus Learning AI - Study Smart", fill=(148, 163, 184), font=font_sub)
    return img


def write_trailer_script(client, text: str) -> Optional[List[str]]:
    """Ask Gemini for four short trailer lines based on the material."""
    prompt = (
        "Write a 4-line movie-style trailer script for the study material below. "
        "Each line is one punchy, factual sentence of at most 18 words. "
        "Return ONLY a JSON list of 4 strings.\n\n"
        f"Material:\n{text[:8000]}"
    )
    raw = call_gemini_text(client, prompt)
    if not raw:
        return None
    cleaned = re.sub(r"^```json|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        script = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if not isinstance(script, list):
        return None
    return [str(line) for line in script[:4]] or None


def generate_trailer_video(
    text: str,
    title: str = "Campus Learning AI Trailer",
    script: Optional[List[str]] = None,
) -> str:
    """Synthesize a high-quality WebM trailer video with cards, progress bar, and cross-fade transitions."""
    width, height = 1280, 720
    fps = 24
    seconds_per_slide = 3
    hold_frames = fps * seconds_per_slide
    fade_frames = 10

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    slides = [("COURSE OVERVIEW", pil_safe(title)[:55])]
    for i, ln in enumerate(script or lines[:4], start=1):
        slides.append((f"KEY HIGHLIGHT #{i}", ln[:150]))
    slides.append(("EXAM READY", "Summarize | Predict | Visualize - Campus Learning AI"))

    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".webm")
    out_path = tmp_file.name
    tmp_file.close()

    fourcc = cv2.VideoWriter_fourcc(*"VP80")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    font_badge = ImageFont.load_default(size=22)
    font_heading = ImageFont.load_default(size=34)
    font_body = ImageFont.load_default(size=38)
    font_footer = ImageFont.load_default(size=20)

    palettes = [
        ((15, 23, 42), (37, 99, 235)),
        ((17, 24, 39), (16, 185, 129)),
        ((23, 37, 84), (139, 92, 246)),
        ((19, 78, 74), (245, 158, 11)),
        ((59, 7, 100), (236, 72, 153)),
        ((15, 23, 42), (59, 130, 246)),
    ]

    rendered_slides: List[np.ndarray] = []
    total_slides = len(slides)

    for idx, (heading, body) in enumerate(slides):
        bg, accent = palettes[idx % len(palettes)]
        pil_img = Image.new("RGB", (width, height), color=bg)
        draw = ImageDraw.Draw(pil_img)

        # Subtle top accent bar
        draw.rectangle([(0, 0), (width, 10)], fill=accent)

        # Center card
        draw.rounded_rectangle(
            [(80, 100), (width - 80, height - 110)],
            radius=24,
            fill=(30, 41, 59),
            outline=accent,
            width=3,
        )

        # Badge pill
        draw.rounded_rectangle([(120, 140), (340, 185)], radius=20, fill=accent)
        draw.text((140, 150), f"SLIDE {idx + 1} OF {total_slides}", fill=(255, 255, 255), font=font_badge)

        # Heading & body
        draw.text((120, 220), heading, fill=(147, 197, 253), font=font_heading)
        wrapped = textwrap.wrap(pil_safe(body), width=44)[:5]
        y = 290
        for wline in wrapped:
            draw.text((120, y), wline, fill=(248, 250, 252), font=font_body)
            y += 56

        # Progress bar at bottom
        progress_w = int(((idx + 1) / total_slides) * (width - 160))
        draw.rounded_rectangle([(80, height - 60), (width - 80, height - 46)], radius=7, fill=(51, 65, 85))
        draw.rounded_rectangle([(80, height - 60), (80 + progress_w, height - 46)], radius=7, fill=accent)
        draw.text((80, height - 92), "Campus Learning AI | Gen AI CIA-3", fill=(148, 163, 184), font=font_footer)

        rendered_slides.append(cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR))

    for idx, frame in enumerate(rendered_slides):
        for _ in range(hold_frames):
            writer.write(frame)
        if idx < len(rendered_slides) - 1:
            next_frame = rendered_slides[idx + 1]
            for f in range(1, fade_frames + 1):
                alpha = f / (fade_frames + 1)
                blended = cv2.addWeighted(frame, 1.0 - alpha, next_frame, alpha, 0)
                writer.write(blended)

    writer.release()
    return out_path


# ---------------------------------------------------------------------------
# Sidebar: API Key & File Upload
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input(
        "Gemini API Key (Optional)",
        value=os.environ.get("GEMINI_API_KEY", ""),
        type="password",
        help="Provide a Gemini API key for live LLM/image generation. Leave blank to use built-in Demo Mode.",
    )
    client = get_genai_client(api_key)
    if client:
        st.success("Gemini API connected")
    else:
        st.info("Running in Demo / Offline Mode (no API key required)")

    st.divider()
    st.header("📂 Upload Study Material")
    uploaded_file = st.file_uploader(
        "Upload Notes / Syllabus (.txt, .md, .pdf)",
        type=["txt", "md", "pdf"],
    )
    use_sample = st.button("Load Sample Lecture Notes")

if "input_text" not in st.session_state:
    st.session_state["input_text"] = SAMPLE_NOTES

if uploaded_file is not None:
    extracted = extract_text_from_upload(uploaded_file)
    if extracted:
        st.session_state["input_text"] = extracted
elif use_sample:
    st.session_state["input_text"] = SAMPLE_NOTES


# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>🎓 Campus Learning AI — Gen AI CIA 3</h1>
        <p>All-in-one study assistant: Summarizer & Quiz Generator • End-Sem Question Predictor • Infographic Generator • Trailer Video Generator</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("📄 View / Edit Input Study Material", expanded=False):
    st.session_state["input_text"] = st.text_area(
        "Current Input Text",
        value=st.session_state["input_text"],
        height=200,
    )

input_text = st.session_state["input_text"].strip()

word_count = len(input_text.split()) if input_text else 0
line_count = len([ln for ln in input_text.splitlines() if ln.strip()]) if input_text else 0
read_mins = max(1, round(word_count / 180)) if word_count else 0

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="stat-card"><div class="stat-value">{word_count}</div><div class="stat-label">Words Loaded</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="stat-card"><div class="stat-value">{line_count}</div><div class="stat-label">Key Lines</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="stat-card"><div class="stat-value">{read_mins} min</div><div class="stat-label">Est. Read Time</div></div>', unsafe_allow_html=True)
with c4:
    mode_label = "Gemini AI" if client else "Demo Mode"
    st.markdown(f'<div class="stat-card"><div class="stat-value">{mode_label}</div><div class="stat-label">Active Engine</div></div>', unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------------------
# Four Modules in Tabs (Single-File Unified Screen)
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📘 Module 1: Summary & Quiz",
        "📝 Module 2: End-Sem Predictor",
        "🎨 Module 3: Infographic",
        "🎬 Module 4: Video Trailer",
    ]
)

# ========================== MODULE 1 ==========================
with tab1:
    st.subheader("Module 1: Summarization & Quiz Generator")
    if st.button("Generate Summary & Quiz", type="primary", key="btn_m1"):
        if not input_text:
            st.warning("Please upload a file or enter study text first.")
        else:
            with st.spinner("Generating summary and quiz..."):
                result = None
                if client:
                    prompt = (
                        "Summarize the following study material with a clear title and bullet takeaways, "
                        "and generate 5 to 6 specific, concept-testing multiple-choice questions directly "
                        "based on the technical details in the material. Return ONLY valid JSON with keys "
                        "'summary' (markdown string) and 'quiz' (list of 5-6 objects with 'question', "
                        "'options' (4 strings), 'answer_index' (0-3), 'explanation').\n\n"
                        f"Material:\n{input_text[:8000]}"
                    )
                    raw = call_gemini_text(client, prompt)
                    if raw:
                        cleaned = re.sub(r"^```json|```$", "", raw.strip(), flags=re.MULTILINE).strip()
                        try:
                            result = json.loads(cleaned)
                        except json.JSONDecodeError:
                            result = None
                if result is None:
                    result = fallback_summary_and_quiz(input_text)
                st.session_state["m1_result"] = result

    if "m1_result" in st.session_state:
        res = st.session_state["m1_result"]
        st.markdown(res["summary"])
        st.divider()
        st.markdown("### 🧠 Interactive Quiz")
        user_answers = []
        for idx, q in enumerate(res["quiz"]):
            st.markdown(f"**Q{idx + 1}. {q['question']}**")
            choice = st.radio(
                f"Select answer for Q{idx + 1}",
                q["options"],
                key=f"quiz_q_{idx}",
                label_visibility="collapsed",
            )
            user_answers.append(q["options"].index(choice))

        if st.button("Submit Quiz", key="btn_submit_quiz"):
            score = 0
            for idx, q in enumerate(res["quiz"]):
                if user_answers[idx] == q["answer_index"]:
                    score += 1
                    st.success(f"Q{idx + 1}: Correct! {q['explanation']}")
                else:
                    correct_opt = q["options"][q["answer_index"]]
                    st.error(f"Q{idx + 1}: Incorrect. Correct answer: **{correct_opt}**. {q['explanation']}")
            st.info(f"Final Score: **{score} / {len(res['quiz'])}**")


# ========================== MODULE 2 ==========================
with tab2:
    st.subheader("Module 2: End-Sem Question Paper Predictor")
    col1, col2 = st.columns(2)
    with col1:
        subject_name = st.text_input("Subject / Course Name", value="Generative AI")
    with col2:
        total_marks = st.selectbox("Exam Pattern", ["100 Marks (Part A/B/C)", "50 Marks (Mid/End Sem)"])

    if st.button("Predict Question Paper", type="primary", key="btn_m2"):
        if not input_text:
            st.warning("Please upload a file or enter study text first.")
        else:
            with st.spinner("Analyzing syllabus & predicting high-probability questions..."):
                predicted = None
                if client:
                    prompt = (
                        f"You are an experienced university professor for '{subject_name}'. "
                        "Based on the study material, predict an End-Semester Question Paper. "
                        "Follow this pattern exactly, including the question counts:\n"
                        f"{describe_pattern(total_marks)}\n"
                        "Tag each question [High Probability] or [Medium Probability]. "
                        f"Output only the paper.\n\nMaterial:\n{input_text[:8000]}"
                    )
                    predicted = call_gemini_text(client, prompt)
                if not predicted:
                    predicted = fallback_exam_predictor(input_text, subject_name, total_marks)
                st.session_state["m2_result"] = predicted

    if "m2_result" in st.session_state:
        st.markdown(st.session_state["m2_result"])


# ========================== MODULE 3 ==========================
with tab3:
    st.subheader("Module 3: Infographic Image Generation")
    infographic_title = st.text_input("Infographic Title", value="Campus Learning AI — Key Concepts")

    if st.button("Generate Infographic", type="primary", key="btn_m3"):
        if not input_text:
            st.warning("Please upload a file or enter study text first.")
        else:
            with st.spinner("Generating infographic..."):
                img_obj = None
                if client:
                    try:
                        img_prompt = (
                            f"Clean modern educational infographic titled '{infographic_title}' "
                            f"summarizing these concepts visually with icons and flat vector style: "
                            f"{input_text[:500]}"
                        )
                        response = client.models.generate_content(
                            model="gemini-3.1-flash-image",
                            contents=img_prompt,
                        )
                        for part in response.candidates[0].content.parts:
                            if part.inline_data:
                                img_obj = Image.open(io.BytesIO(part.inline_data.data))
                                break
                    except Exception as exc:
                        st.info(f"Image model unavailable, using the Pillow renderer. ({exc})")

                if img_obj is None:
                    img_obj = render_fallback_infographic(input_text, infographic_title)

                st.session_state["m3_image"] = img_obj

    if "m3_image" in st.session_state:
        img = st.session_state["m3_image"]
        st.image(img, caption="Generated Study Infographic", width=720)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        st.download_button(
            "⬇️ Download Infographic (PNG)",
            data=buf.getvalue(),
            file_name="study_infographic.png",
            mime="image/png",
        )


# ========================== MODULE 4 ==========================
with tab4:
    st.subheader("Module 4: Video Generation (Input File Trailer)")
    trailer_title = st.text_input("Trailer Title", value="Course & Notes Trailer")

    if st.button("Generate Trailer Video", type="primary", key="btn_m4"):
        if not input_text:
            st.warning("Please upload a file or enter study text first.")
        else:
            with st.spinner("Rendering WebM trailer video..."):
                script = write_trailer_script(client, input_text) if client else None
                video_path = generate_trailer_video(input_text, trailer_title, script)
                st.session_state["m4_video"] = video_path

    if "m4_video" in st.session_state and os.path.exists(st.session_state["m4_video"]):
        with open(st.session_state["m4_video"], "rb") as vf:
            video_bytes = vf.read()
        st.video(video_bytes, format="video/webm")
        st.download_button(
            "⬇️ Download Trailer Video (WEBM)",
            data=video_bytes,
            file_name="study_trailer.webm",
            mime="video/webm",
        )
