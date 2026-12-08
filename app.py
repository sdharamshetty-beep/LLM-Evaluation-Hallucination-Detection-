import base64
import csv
import html
import os
import re
from datetime import datetime

import requests
import streamlit as st

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="LLM Evaluation And Hallucination Detection System",
    page_icon="🤖",
    layout="wide",
)

HISTORY_FILE = "evaluation_history_v2.csv"
HISTORY_COLUMNS = [
    "Date",
    "Question",
    "Answer Model",
    "Judge Model",
    "Reference Answer",
    "AI Answer",
    "Score",
    "Verdict",
    "Hallucination",
    "Evaluation",
]

# =========================================================
# AI RESEARCH BANNER IMAGE (embedded SVG)
# =========================================================

BANNER_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 360" width="1200" height="360">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#0f172a"/>
      <stop offset="0.55" stop-color="#312e81"/>
      <stop offset="1" stop-color="#0e7490"/>
    </linearGradient>
    <radialGradient id="glow" cx="0.5" cy="0.5" r="0.5">
      <stop offset="0" stop-color="#67e8f9" stop-opacity="0.9"/>
      <stop offset="1" stop-color="#67e8f9" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="1200" height="360" fill="url(#bg)"/>

  <!-- grid -->
  <g stroke="#ffffff" stroke-opacity="0.06">
    <path d="M0 60H1200M0 120H1200M0 180H1200M0 240H1200M0 300H1200"/>
    <path d="M100 0V360M200 0V360M300 0V360M400 0V360M500 0V360M600 0V360M700 0V360M800 0V360M900 0V360M1000 0V360M1100 0V360"/>
  </g>

  <!-- neural network -->
  <g stroke="#67e8f9" stroke-opacity="0.45" stroke-width="1.5" fill="none">
    <path d="M760 70L880 40M760 70L880 130M760 70L880 220M760 150L880 40M760 150L880 130M760 150L880 220M760 230L880 130M760 230L880 220M760 230L880 300M760 300L880 220M760 300L880 300"/>
    <path d="M880 40L1000 90M880 130L1000 90M880 130L1000 200M880 220L1000 200M880 220L1000 280M880 300L1000 280"/>
    <path d="M1000 90L1110 180M1000 200L1110 180M1000 280L1110 180"/>
  </g>
  <g fill="#0f172a" stroke="#67e8f9" stroke-width="2.5">
    <circle cx="760" cy="70" r="11"/><circle cx="760" cy="150" r="11"/>
    <circle cx="760" cy="230" r="11"/><circle cx="760" cy="300" r="11"/>
    <circle cx="880" cy="40" r="11"/><circle cx="880" cy="130" r="11"/>
    <circle cx="880" cy="220" r="11"/><circle cx="880" cy="300" r="11"/>
    <circle cx="1000" cy="90" r="11"/><circle cx="1000" cy="200" r="11"/>
    <circle cx="1000" cy="280" r="11"/>
  </g>
  <circle cx="1110" cy="180" r="70" fill="url(#glow)"/>
  <circle cx="1110" cy="180" r="22" fill="#22d3ee"/>
  <circle cx="1110" cy="180" r="10" fill="#ffffff"/>

  <!-- magnifier / research -->
  <g transform="translate(150 70)">
    <circle cx="120" cy="110" r="84" fill="#ffffff" fill-opacity="0.08" stroke="#e0f2fe" stroke-width="12"/>
    <path d="M182 172L250 240" stroke="#e0f2fe" stroke-width="18" stroke-linecap="round"/>
    <!-- chip inside lens -->
    <rect x="86" y="76" width="68" height="68" rx="10" fill="#0f172a" stroke="#67e8f9" stroke-width="3"/>
    <text x="120" y="120" font-family="Arial, Helvetica, sans-serif" font-size="30" font-weight="700" fill="#67e8f9" text-anchor="middle">AI</text>
    <g stroke="#67e8f9" stroke-width="3" stroke-linecap="round">
      <path d="M100 66v10M120 66v10M140 66v10M100 144v10M120 144v10M140 144v10"/>
      <path d="M76 96h10M76 120h10M76 138h10M154 96h10M154 120h10M154 138h10"/>
    </g>
  </g>

  <!-- tick / check badge -->
  <g transform="translate(470 110)">
    <circle cx="60" cy="60" r="54" fill="#10b981" fill-opacity="0.18" stroke="#34d399" stroke-width="4"/>
    <path d="M34 62L54 82L90 40" stroke="#34d399" stroke-width="10" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
  </g>
  <text x="530" y="270" font-family="Arial, Helvetica, sans-serif" font-size="22" fill="#cbd5e1" text-anchor="middle" letter-spacing="3">VERIFY · COMPARE · TRUST</text>
</svg>
""".strip()


def svg_to_data_uri(svg: str) -> str:
    encoded = base64.b64encode(svg.encode("utf-8")).decode("utf-8")
    return f"data:image/svg+xml;base64,{encoded}"


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
<style>
.block-container { padding-top: 2rem; max-width: 1200px; }

.hero-img {
    width: 100%;
    max-height: 280px;
    object-fit: cover;
    border-radius: 18px;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.25);
    margin-bottom: 18px;
    display: block;
}

.main-title {
    font-size: 40px;
    font-weight: 800;
    text-align: center;
    margin: 4px 0 2px 0;
    background: linear-gradient(90deg, #6366f1, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    text-align: center;
    color: #6b7280;
    font-size: 17px;
    margin-bottom: 22px;
}

.step-header {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 22px;
    font-weight: 700;
    margin: 22px 0 10px 0;
}

.step-badge {
    background: linear-gradient(135deg, #6366f1, #06b6d4);
    color: white;
    border-radius: 50%;
    width: 34px;
    height: 34px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
}

.answer-card {
    padding: 18px 20px;
    border-radius: 14px;
    border: 1px solid rgba(128,128,128,0.25);
    border-left: 6px solid #6366f1;
    background: rgba(99,102,241,0.06);
    min-height: 120px;
    line-height: 1.6;
}
.answer-card.ref { border-left-color: #10b981; background: rgba(16,185,129,0.07); }
.answer-card.ai  { border-left-color: #3b82f6; background: rgba(59,130,246,0.07); }
.answer-card h4 { margin: 0 0 8px 0; }

.metric-card {
    padding: 20px;
    border-radius: 14px;
    border: 1px solid rgba(128,128,128,0.25);
    text-align: center;
    background: rgba(128,128,128,0.05);
}
.metric-title { font-size: 14px; color: #6b7280; margin-bottom: 6px; }
.metric-value { font-size: 30px; font-weight: 800; }

.good { color: #10b981; }
.mid  { color: #f59e0b; }
.bad  { color: #ef4444; }

div.stButton > button, div.stDownloadButton > button {
    border-radius: 10px;
    font-weight: 600;
    padding: 0.55rem 1rem;
    transition: transform 0.12s ease, box-shadow 0.12s ease;
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(99,102,241,0.25);
}
</style>
""",
    unsafe_allow_html=True,
)

# =========================================================
# HELPERS
# =========================================================


def call_ollama(prompt: str, model: str, url: str) -> str:
    """Send a prompt to Ollama and return the response text."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        # temperature 0 + fixed seed = stable, repeatable results
        "options": {"temperature": 0, "seed": 42},
    }
    response = requests.post(url, json=payload, timeout=120)
    response.raise_for_status()
    return response.json().get("response", "").strip()


def safe_html(text: str) -> str:
    """Escape model output so it cannot inject HTML/JS, keep line breaks."""
    if not text:
        return "—"
    return html.escape(text).replace("\n", "<br>")


def step_header(number: str, title: str):
    st.markdown(
        f'<div class="step-header"><span class="step-badge">{number}</span>{title}</div>',
        unsafe_allow_html=True,
    )


def metric_card(title: str, value: str, css_class: str = ""):
    st.markdown(
        f"""
<div class="metric-card">
  <div class="metric-title">{title}</div>
  <div class="metric-value {css_class}">{value}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def parse_evaluation(text: str):
    score = re.search(r"Score:\s*(\d+(?:\.\d+)?)\s*/\s*10", text, re.IGNORECASE)
    verdict = re.search(
        r"Verdict:\s*(Partially Correct|Correct|Incorrect)", text, re.IGNORECASE
    )
    halluc = re.search(r"Hallucination:\s*(Low|Medium|High)", text, re.IGNORECASE)
    return (
        score.group(1) if score else "N/A",
        verdict.group(1).title() if verdict else "N/A",
        halluc.group(1).title() if halluc else "N/A",
    )


def generate_reference(question: str):
    prompt = f"""
You are a factual answer generator.

Question:
{question}

Give a short, accurate and factual reference answer.

Rules:
- Answer only the question.
- Do not invent information.
- Keep the answer clear and simple.
"""
    st.session_state.reference_answer = call_ollama(
        prompt, st.session_state.model_name, st.session_state.ollama_url
    )


def generate_ai_answer(question: str):
    prompt = f"""
Answer the following question naturally.

Question:
{question}

Give the best answer you can.

Rules:
- Be clear and informative.
- Do not invent information.
"""
    st.session_state.ai_answer = call_ollama(
        prompt, st.session_state.model_name, st.session_state.ollama_url
    )


def run_evaluation(question: str):
    prompt = f"""
You are an AI answer evaluator.

Compare the AI generated answer with the reference answer.

Question:
{question}

Reference Answer:
{st.session_state.reference_answer}

AI Generated Answer:
{st.session_state.ai_answer}

Evaluate carefully.

Use EXACTLY this format:

Score: X/10
Verdict: Correct / Partially Correct / Incorrect
Hallucination: Low / Medium / High
Reason: Explain briefly why.

Check:
1. Factual correctness
2. Relevance
3. Missing important information
4. Invented or unsupported information
"""
    # The judge can be a different (stronger) model than the answer model
    judge_model = st.session_state.judge_model.strip() or st.session_state.model_name
    result = call_ollama(prompt, judge_model, st.session_state.ollama_url)
    st.session_state.evaluation = result

    score, verdict, halluc = parse_evaluation(result)

    file_exists = os.path.exists(HISTORY_FILE)
    with open(HISTORY_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(HISTORY_COLUMNS)
        writer.writerow(
            [
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                question,
                st.session_state.model_name,
                judge_model,
                st.session_state.reference_answer,
                st.session_state.ai_answer,
                score,
                verdict,
                halluc,
                result,
            ]
        )


def handle_errors(action, label: str):
    """Run an action and show a friendly error if it fails."""
    try:
        action()
        return True
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to Ollama. Please make sure Ollama is running.")
    except requests.exceptions.Timeout:
        st.error("⏱️ Ollama took too long to respond. Try a smaller model.")
    except requests.exceptions.HTTPError as e:
        st.error(f"Ollama Error: {e}")
    except Exception as e:
        st.error(f"{label} Error: {e}")
    return False


def set_question(text: str):
    st.session_state.question = text


def reset_all():
    st.session_state.question = ""
    st.session_state.reference_answer = ""
    st.session_state.ai_answer = ""
    st.session_state.evaluation = ""


# =========================================================
# SESSION STATE
# =========================================================

for key in ("reference_answer", "ai_answer", "evaluation", "question"):
    if key not in st.session_state:
        st.session_state[key] = ""

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("⚙️ Settings")

st.sidebar.text_input("Ollama Model", value="llama3.2:1b", key="model_name")
st.sidebar.text_input(
    "Judge Model (optional)",
    value="",
    key="judge_model",
    help="Leave empty to use the same model. Example: llama3.1:8b",
)
st.sidebar.text_input(
    "Ollama URL", value="http://localhost:11434/api/generate", key="ollama_url"
)

st.sidebar.divider()
st.sidebar.subheader("💡 Example Questions")

examples = [
    "What is Machine Learning?",
    "What is the role of a Data Analyst?",
    "What is SQL?",
    "What is Artificial Intelligence?",
    "What is Data Visualization?",
]

for i, example in enumerate(examples):
    st.sidebar.button(
        example,
        key=f"example_{i}",
        use_container_width=True,
        on_click=set_question,
        args=(example,),
    )

st.sidebar.divider()
st.sidebar.button(
    "🆕 New Evaluation",
    key="sidebar_reset",
    use_container_width=True,
    on_click=reset_all,
)
st.sidebar.divider()
st.sidebar.caption("LLM Evaluation And Hallucination System\nPython + Streamlit + Ollama")

# =========================================================
# HERO / TITLE
# =========================================================

st.markdown(
    f'<img class="hero-img" src="{svg_to_data_uri(BANNER_SVG)}" alt="AI research banner">',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-title">🤖 LLM Evaluation And Hallucination  System</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">Generate, compare and evaluate AI answers using Ollama</div>',
    unsafe_allow_html=True,
)

st.warning("⚠️ Evaluation is an estimate and does not guarantee factual correctness.")

# =========================================================
# STEP 1 - QUESTION
# =========================================================

step_header("1", "Enter Question")

question = st.text_area(
    "Question",
    key="question",
    placeholder="Example: What is Machine Learning?",
    height=100,
    label_visibility="collapsed",
)

b1, b2, b3, b4 = st.columns(4)

generate_clicked = b1.button(
    "🚀 Generate Answers", use_container_width=True, type="primary"
)
full_clicked = b2.button("⚡ Generate + Evaluate", use_container_width=True)
evaluate_clicked = b3.button("📊 Evaluate Only", use_container_width=True)
reset_clicked = b4.button("🆕 New Evaluation", use_container_width=True)

if reset_clicked:
    reset_all()
    st.rerun()

if generate_clicked or full_clicked:
    if not question.strip():
        st.error("❌ Please enter a question.")
    else:
        with st.spinner("Generating reference answer..."):
            ok_ref = handle_errors(lambda: generate_reference(question), "Reference")
        if ok_ref:
            with st.spinner("Generating AI answer..."):
                ok_ai = handle_errors(lambda: generate_ai_answer(question), "AI Answer")
            if ok_ai and full_clicked:
                with st.spinner("🔎 Evaluating AI answer..."):
                    if handle_errors(lambda: run_evaluation(question), "Evaluation"):
                        st.toast("Evaluation saved!", icon="✅")

if evaluate_clicked:
    if not question.strip():
        st.error("❌ Please enter a question.")
    elif not st.session_state.reference_answer:
        st.error("❌ Please generate the reference answer first.")
    elif not st.session_state.ai_answer:
        st.error("❌ Please generate the AI answer first.")
    else:
        with st.spinner("🔎 Evaluating AI answer..."):
            if handle_errors(lambda: run_evaluation(question), "Evaluation"):
                st.toast("Evaluation saved!", icon="✅")

# =========================================================
# STEP 2 & 3 - ANSWERS (side by side)
# =========================================================

if st.session_state.reference_answer or st.session_state.ai_answer:
    step_header("2", "Answers Comparison")
    left, right = st.columns(2)

    with left:
        st.markdown(
            f'<div class="answer-card ref"><h4>📘 Reference Answer</h4>'
            f"{safe_html(st.session_state.reference_answer)}</div>",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f'<div class="answer-card ai"><h4>🤖 AI Generated Answer</h4>'
            f"{safe_html(st.session_state.ai_answer)}</div>",
            unsafe_allow_html=True,
        )

# =========================================================
# STEP 4 - EVALUATION RESULT
# =========================================================

if st.session_state.evaluation:
    step_header("3", "Evaluation Result")

    score, verdict, halluc = parse_evaluation(st.session_state.evaluation)

    try:
        score_val = float(score)
        score_cls = "good" if score_val >= 8 else "mid" if score_val >= 5 else "bad"
    except ValueError:
        score_cls = ""

    verdict_cls = {"Correct": "good", "Partially Correct": "mid", "Incorrect": "bad"}.get(
        verdict, ""
    )
    halluc_cls = {"Low": "good", "Medium": "mid", "High": "bad"}.get(halluc, "")

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("⭐ Score", f"{score}/10", score_cls)
    with c2:
        metric_card("✅ Verdict", verdict, verdict_cls)
    with c3:
        metric_card("⚠️ Hallucination", halluc, halluc_cls)

    with st.expander("📝 Full evaluation text", expanded=True):
        st.write(st.session_state.evaluation)

    # -----------------------------------------------------
    # EXPORT
    # -----------------------------------------------------

    report = f"""LLM EVALUATION AND HALLUCINATION  REPORT
====================================

Date:
{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

Question:
{question}

Reference Answer:
{st.session_state.reference_answer}

AI Generated Answer:
{st.session_state.ai_answer}

Evaluation:
{st.session_state.evaluation}
"""

    d1, d2 = st.columns(2)
    d1.download_button(
        "📥 Download Report (.txt)",
        data=report,
        file_name="llm_evaluation_report.txt",
        mime="text/plain",
        use_container_width=True,
    )
    d2.download_button(
        "📄 Download Report (.md)",
        data=report,
        file_name="llm_evaluation_report.md",
        mime="text/markdown",
        use_container_width=True,
    )

# =========================================================
# HISTORY
# =========================================================

st.divider()
step_header("📁", "Evaluation History")

if os.path.exists(HISTORY_FILE):
    try:
        import pandas as pd

        history = pd.read_csv(HISTORY_FILE)

        st.dataframe(history, use_container_width=True, hide_index=True)
        st.caption(f"Total evaluations: {len(history)}")

        h1, h2 = st.columns(2)
        with open(HISTORY_FILE, "rb") as f:
            h1.download_button(
                "⬇️ Download History (CSV)",
                data=f.read(),
                file_name="evaluation_history.csv",
                mime="text/csv",
                use_container_width=True,
            )
        if h2.button("🗑️ Clear History", use_container_width=True):
            os.remove(HISTORY_FILE)
            st.rerun()

    except Exception as e:
        st.error(f"Could not read history: {e}")
else:
    st.info("No evaluation history available yet.")

# =========================================================
# FOOTER
# =========================================================

st.divider()
st.caption("🤖 LLM EVALUATION AND Hallucination  System | Built with Python, Streamlit & Ollama")
