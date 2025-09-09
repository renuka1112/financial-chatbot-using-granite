"""
app.py - Granite Finance Chatbot (Streamlit) - With Ollama Integration + News API

Features:
- Chat UI (st.chat_message)
- Upload PDF / DOCX / TXT and preview
- Summarize docs with Granite / Ollama
- Ask financial questions with AI + fallback
- Show trending finance news (NewsAPI)
- Download chat transcript
"""

import os
import requests
import streamlit as st
from dotenv import load_dotenv
from datetime import datetime
import textwrap

# Document parsing
import PyPDF2
import docx  # python-docx

# Ollama Integration
import ollama

# Load .env
load_dotenv()

# -----------------------
# Config / Constants
# -----------------------
HF_TOKEN = os.getenv("HUGGINGFACE_API_KEY") or None
NEWS_API_KEY = os.getenv("NEWS_API_KEY") or None

# --- IBM Granite 3B endpoint ---
MODEL_ENDPOINTS = [
    "https://api-inference.huggingface.co/models/ibm/granite-3b-code-instruct"
]

# --- Ollama fallback model ---
OLLAMA_MODEL = 'granite3.3:2b' 

# UI constants
DOC_PREVIEW_CHARS = 10000
DOC_SUMMARY_TOKENS = 300
ANSWER_TOKENS = 600
API_TIMEOUT = 120  # seconds

# -----------------------
# Helpers: document extractors
# -----------------------
def extract_text_from_pdf(uploaded_file) -> str:
    try:
        uploaded_file.seek(0)
        reader = PyPDF2.PdfReader(uploaded_file)
        return "\n".join([p.extract_text() or "" for p in reader.pages]).strip()
    except Exception as e:
        return f"[Error reading PDF: {e}]"

def extract_text_from_docx(uploaded_file) -> str:
    try:
        uploaded_file.seek(0)
        doc = docx.Document(uploaded_file)
        return "\n".join([p.text for p in doc.paragraphs if p.text]).strip()
    except Exception as e:
        return f"[Error reading DOCX: {e}]"

def extract_text_from_txt(uploaded_file) -> str:
    try:
        uploaded_file.seek(0)
        return uploaded_file.read().decode("utf-8", errors="ignore")
    except Exception as e:
        return f"[Error reading TXT: {e}]"

# -----------------------
# News API integration
# -----------------------
def fetch_financial_news():
    if not NEWS_API_KEY:
        return ["[NEWS API key not configured in .env]"]

    url = f"https://newsapi.org/v2/top-headlines?category=business&language=en&pageSize=5&apiKey={NEWS_API_KEY}"
    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200:
            articles = resp.json().get("articles", [])
            return [f"🔹 [{a['title']}]({a['url']})" for a in articles if a.get("title") and a.get("url")]
        return [f"[Error fetching news: {resp.status_code}]"]
    except Exception as e:
        return [f"[Error fetching news: {e}]"]

# -----------------------
# AI Client (Granite + Ollama)
# -----------------------
class GraniteClient:
    def __init__(self, hf_token=None, endpoints=None):
        self.hf_token = hf_token or HF_TOKEN
        self.endpoints = endpoints or MODEL_ENDPOINTS
        self.current_endpoint = 0

    def _build_prompt(self, system_instructions: str, user_query: str) -> str:
        return textwrap.dedent(f"""
            Instruction: {system_instructions}
            Input: {user_query}
            Response:
        """)

    def _call_ollama(self, system_prompt: str, user_prompt: str, max_tokens: int):
        try:
            messages = [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt},
            ]
            response = ollama.chat(model=OLLAMA_MODEL, messages=messages)
            return response['message']['content']
        except Exception as e:
            return f"[Ollama Error: {e}]"

    def _call_endpoint(self, prompt: str, max_tokens: int = ANSWER_TOKENS):
        if not self.hf_token:
            raise RuntimeError("No Hugging Face token configured.")
        headers = {"Authorization": f"Bearer {self.hf_token}", "Content-Type": "application/json"}
        payload = {"inputs": prompt, "parameters": {"max_new_tokens": max_tokens, "return_full_text": False}}
        for i in range(len(self.endpoints)):
            url = self.endpoints[(self.current_endpoint + i) % len(self.endpoints)]
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=API_TIMEOUT)
                if resp.status_code == 200:
                    data = resp.json()
                    out = data[0].get("generated_text", "") if isinstance(data, list) and data else ""
                    if out:
                        self.current_endpoint = (self.current_endpoint + i) % len(self.endpoints)
                        return out.strip()
                else:
                    continue
            except requests.exceptions.RequestException:
                continue
        raise RuntimeError("All Hugging Face endpoints failed.")

    def summarize_document(self, doc_text: str) -> str:
        if not doc_text:
            return ""
        system = "You are a professional financial analyst. Provide a concise summary (5-8 bullets). Highlight benefits, risks, and 3 recommended next steps."
        user_prompt = f"Document:\n\n{doc_text[:8000]}\n\nPlease summarize."
        if st.session_state.get("use_ollama"):
            return self._call_ollama(system, user_prompt, max_tokens=DOC_SUMMARY_TOKENS)
        if not self.hf_token:
            return "\n\n".join(doc_text.split("\n\n")[:3])[:800] + "..."
        prompt = self._build_prompt(system, user_prompt)
        try:
            return self._call_endpoint(prompt, max_tokens=DOC_SUMMARY_TOKENS)
        except Exception as e:
            return f"[Summary failed: {e}]"

    def answer_question(self, question: str, doc_summary: str = "", doc_snippet: str = "") -> str:
        system = "You are a professional and cautious financial advisor. Provide clear, practical advice with brief risk disclaimers."
        context = ""
        if doc_summary:
            context += f"Document summary:\n{doc_summary}\n\n"
        if doc_snippet:
            context += f"Document snippet:\n{doc_snippet}\n\n"
        user_prompt = context + question

        if st.session_state.get("use_ollama"):
            return self._call_ollama(system, user_prompt, max_tokens=ANSWER_TOKENS)

        prompt = self._build_prompt(system, user_prompt)
        try:
            return self._call_endpoint(prompt, max_tokens=ANSWER_TOKENS)
        except Exception as e:
            return f"(Fallback answer) Unable to reach API. Error: {e}"

# -----------------------
# Streamlit UI
# -----------------------
st.set_page_config(page_title="Granite Finance Chatbot", page_icon="💰", layout="wide")

st.markdown(
    """<style>
      .title { font-size: 28px; font-weight:700; color:#073b4c; } 
      .subtitle { color:#4b4b4b; margin-bottom:14px; }
      .doc-preview { background: #fafafa; padding:10px; border-radius:6px; font-family: monospace; white-space: pre-wrap; }
    </style>""",
    unsafe_allow_html=True,
)

st.markdown('<div class="title">💰 Granite Finance Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload docs, ask questions, get financial insights. Powered by IBM Granite & Ollama.</div>', unsafe_allow_html=True)

main_col, right_col = st.columns([2.5, 1.5])  # widened right sidebar

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "doc_text" not in st.session_state:
    st.session_state["doc_text"] = ""
if "doc_summary" not in st.session_state:
    st.session_state["doc_summary"] = ""
if "use_ollama" not in st.session_state:
    st.session_state["use_ollama"] = False

granite = GraniteClient()

# -----------------------
# Sidebar (Documents + News)
# -----------------------
with right_col:
    st.header("📂 Document & Tools")
    uploaded_file = st.file_uploader("Upload financial document", type=["pdf", "docx", "txt"])
    if uploaded_file:
        name = uploaded_file.name.lower()
        if name.endswith(".pdf"):
            st.session_state["doc_text"] = extract_text_from_pdf(uploaded_file)
        elif name.endswith(".docx"):
            st.session_state["doc_text"] = extract_text_from_docx(uploaded_file)
        else:
            st.session_state["doc_text"] = extract_text_from_txt(uploaded_file)

        st.success("✅ Document uploaded.")
        st.markdown("**Preview**")
        st.code(st.session_state["doc_text"][:DOC_PREVIEW_CHARS], language=None)

        if st.button("🔎 Summarize document (AI)"):
            with st.spinner("Summarizing document..."):
                st.session_state["doc_summary"] = granite.summarize_document(st.session_state["doc_text"])
            st.success("✅ Document summarized.")

        if st.session_state["doc_summary"]:
            st.markdown("### 📄 Document Summary")
            st.write(st.session_state["doc_summary"])

    st.markdown("---")
    st.subheader("📰 Trending Finance News")
    news_items = fetch_financial_news()
    for n in news_items:
        st.markdown(n)

    st.markdown("---")
    st.write("Quick actions")
    if st.button("💡 Smart Budget Plan"):
        st.session_state["chat_history"].append({"role": "user", "content": "Create a budget plan for a moderate income.", "time": datetime.utcnow().isoformat()})
    if st.button("📈 Investment Strategy"):
        st.session_state["chat_history"].append({"role": "user", "content": "Recommend a diversified investment allocation for a moderate risk investor.", "time": datetime.utcnow().isoformat()})
    if st.button("🎯 Debt Payoff Plan"):
        st.session_state["chat_history"].append({"role": "user", "content": "Provide a debt payoff plan for highest-interest debts.", "time": datetime.utcnow().isoformat()})

    st.markdown("---")
    st.write("Model settings")
    st.text("Hugging Face token: " + ("loaded" if HF_TOKEN else "NOT CONFIGURED"))
    with st.expander("Advanced / Toggle"):
        st.checkbox("Use Ollama (local) if available", key="use_ollama")
        st.caption(f"Requires Ollama server running with '{OLLAMA_MODEL}'.")

    st.markdown("---")
    if st.button("📥 Download chat transcript"):
        txt = [f"[{m.get('time', '')}] {m['role'].upper()}: {m['content']}" for m in st.session_state["chat_history"]]
        st.download_button("Download .txt", data="\n\n".join(txt), file_name="granite_chat_transcript.txt")

# -----------------------
# Main Chat
# -----------------------
with main_col:
    st.subheader("💬 Chat")
    if not st.session_state["chat_history"]:
        greeting = "Hello — I am your financial assistant. Upload a document, check news, or ask any finance question."
        st.session_state["chat_history"].append({"role": "assistant", "content": greeting, "time": datetime.utcnow().isoformat()})

    for msg in st.session_state["chat_history"]:
        st.chat_message(msg["role"]).markdown(msg["content"])

    user_input = st.chat_input("Ask about your finances or the uploaded document...")
    if user_input:
        st.session_state["chat_history"].append({"role": "user", "content": user_input, "time": datetime.utcnow().isoformat()})
        st.rerun()

    history = st.session_state["chat_history"]
    if history and history[-1]["role"] == "user":
        question = history[-1]["content"]
        doc_summary = st.session_state.get("doc_summary", "")
        doc_text = st.session_state.get("doc_text", "")
        doc_snippet = doc_text[:2000] if doc_text else ""

        model_used = f"Ollama ({OLLAMA_MODEL})" if st.session_state["use_ollama"] else "Granite 3B"
        with st.chat_message("assistant"):
            with st.spinner(f"{model_used} thinking..."):
                answer = granite.answer_question(question, doc_summary=doc_summary, doc_snippet=doc_snippet)
                st.markdown(answer)
        st.session_state["chat_history"].append({"role": "assistant", "content": answer, "time": datetime.utcnow().isoformat()})
        st.rerun()
