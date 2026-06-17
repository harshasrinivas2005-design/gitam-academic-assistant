import streamlit as st
import os
import re
import json
import time
import threading
from datetime import datetime, date
from dotenv import load_dotenv

import google.generativeai as genai
from pypdf import PdfReader

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# -----------------------
# LOAD ENV VARIABLES
# -----------------------
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("❌ GEMINI_API_KEY not found in .env file")
    st.stop()

genai.configure(api_key=api_key)

ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD")

# -----------------------
# DAILY USAGE LIMITS
# (Simple file-based counters since there's no login system yet —
#  these are GLOBAL daily caps shared by all visitors, not per-person)
# -----------------------
USAGE_LOG_FILE = "usage_log.json"
DAILY_QUESTION_LIMIT = 15


def load_usage_log():
    if not os.path.exists(USAGE_LOG_FILE):
        return {"date": str(date.today()), "questions": 0, "uploads": 0}

    with open(USAGE_LOG_FILE, "r") as f:
        log = json.load(f)

    if log.get("date") != str(date.today()):
        log = {"date": str(date.today()), "questions": 0, "uploads": 0}

    return log


def save_usage_log(log):
    with open(USAGE_LOG_FILE, "w") as f:
        json.dump(log, f)


def increment_usage(kind):
    log = load_usage_log()
    log[kind] += 1
    save_usage_log(log)
    return log[kind]

# -----------------------
# EMBEDDINGS + VECTOR DB
# -----------------------
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding
)

# -----------------------
# GEMINI MODEL
# -----------------------
model = genai.GenerativeModel("gemini-2.5-flash")

# -----------------------
# TRANSLATE QUESTION TO ENGLISH (FOR RETRIEVAL ONLY)
# -----------------------
def translate_to_english(question):
    translate_prompt = f"""
Translate the following question to English.
Only output the translated question text, nothing else, no quotes, no explanation.

Question: {question}
"""
    try:
        translation_response = model.generate_content(translate_prompt)
        translated = translation_response.text.strip()
        return translated if translated else question
    except Exception:
        return question

# -----------------------
# KEYWORD FALLBACK SEARCH
# -----------------------
STOPWORDS = {"when", "what", "where", "does", "this", "that", "year", "college", "holiday"}

def keyword_search(search_query, limit=8):
    all_data = db.get()
    texts = all_data["documents"]
    metadatas = all_data["metadatas"]

    words = [
        w.strip("?,.!").lower()
        for w in search_query.split()
        if len(w.strip("?,.!")) > 3
        and w.strip("?,.!").lower() not in STOPWORDS
        and not w.strip("?,.!").isdigit()
    ]

    matches = []
    for text, meta in zip(texts, metadatas):
        text_lower = text.lower()
        if any(word in text_lower for word in words):
            matches.append((text, meta))

    return matches[:limit]

# -----------------------
# RETRIEVAL (split out from generation so the LLM call can run
# in a background thread, which is what makes the Stop button work)
# -----------------------
def retrieve_context(question):
    search_query = translate_to_english(question)

    vector_docs = db.similarity_search(search_query, k=6)
    vector_pairs = [(doc.page_content, doc.metadata) for doc in vector_docs]

    keyword_pairs = keyword_search(search_query, limit=8)

    combined_pairs = vector_pairs + [
        pair for pair in keyword_pairs if pair not in vector_pairs
    ]

    labeled_chunks = []
    for text, meta in combined_pairs:
        label = meta.get("year_label", "Unknown")
        labeled_chunks.append(f"[Source: {label}] {text}")

    context = "\n\n".join(labeled_chunks) if labeled_chunks else "No relevant documents found."
    return context, combined_pairs


def build_prompt(question, context):
    today_str = datetime.now().strftime("%B %d, %Y")

    prompt = f"""
You are AskGitam, a multilingual academic assistant for GITAM University.

Today's real-world date is {today_str}.

Rules:
1. Use ONLY the context below. Do NOT use outside knowledge.
2. Each piece of context starts with a [Source: ...] tag telling you which
   academic year it belongs to. Use this tag to identify the correct entry.
3. Academic year tags use the format "AY YYYY-YY" (e.g., "AY 2025-26"),
   spanning roughly from June/July of the first year through May/June of
   the second year. For example, "AY 2025-26" covers June 2025 through
   May 2026, and "AY 2026-27" covers June 2026 through May 2027.
4. The question may reference a plain calendar month/year (e.g.,
   "August 2025", "Diwali 2026") instead of an "AY ..." label. In that
   case, work out which "AY ..." tag's range (per rule 3) contains that
   month, and treat entries under that tag as the correct match — even
   though the question itself never says "AY".
5. If the question asks about a specific year, only use entries whose
   matching [Source: AY ...] tag (per rules 3-4) applies to that year.
6. If multiple matching entries exist across different academic years,
   list each one separately along with its [Source: ...] tag.
7. Only say a year is "not covered" if the month/year in the question
   truly falls outside every [Source: ...] tag's range in the context —
   do not say this just because the question didn't use the "AY" format.
8. Respond in the same language the original question was asked in.
   If the question is in Hindi, answer in Hindi. If in Telugu, answer in
   Telugu. If in English, answer in English.
9. If nothing relevant appears in the context at all, reply in the same
   language as the original question with the meaning of:
   "Not found in college documents."

Context:
{context}

Original Question:
{question}

Answer:
"""
    return prompt


def generate_worker(prompt, result_holder, stop_event):
    """
    Runs in a background thread so the main Streamlit script stays free
    to render the Stop button and react to clicks while the model is
    still streaming its answer.
    """
    try:
        stream = model.generate_content(prompt, stream=True)
        text_so_far = ""
        last_chunk = None
        for chunk in stream:
            if stop_event.is_set():
                result_holder["stopped"] = True
                break
            last_chunk = chunk
            try:
                piece = chunk.text
            except Exception:
                piece = ""
            if piece:
                text_so_far += piece
                result_holder["text"] = text_so_far

        # The stream finished (or was stopped) without an exception, but if
        # we never got any text, Gemini likely blocked the answer (safety /
        # recitation) rather than failing outright. Surface that reason.
        if not text_so_far and not result_holder.get("stopped") and last_chunk is not None:
            try:
                finish_reason = last_chunk.candidates[0].finish_reason
                result_holder["error"] = f"No text returned (finish_reason={finish_reason})"
            except Exception:
                pass
    except Exception as e:
        # Print full details to the terminal running `streamlit run app.py`
        # so the actual cause is visible, instead of disappearing silently.
        import traceback
        traceback.print_exc()
        result_holder["error"] = f"{type(e).__name__}: {e}"
    finally:
        result_holder["done"] = True

# -----------------------
# ADMIN: UPLOAD + RE-INDEX HELPERS
# (Mirrors the cleaning/chunking logic from ingest.py so newly
#  uploaded documents are processed exactly like the original ones)
# -----------------------
DATA_FOLDER = "data"

NOISE_TOKENS = {
    "sa", "su", "m", "mo", "tu", "we", "w", "th", "fr", "f",
    "date", "description"
}


def is_noise_line(line, threshold=0.6):
    tokens = line.split()
    if not tokens:
        return True

    noise_count = 0
    for token in tokens:
        cleaned = token.strip().lower()
        if cleaned.isdigit() and 1 <= int(cleaned) <= 31:
            noise_count += 1
        elif cleaned in NOISE_TOKENS:
            noise_count += 1

    return (noise_count / len(tokens)) > threshold


def detect_academic_year(text):
    match = re.search(r"20\d{2}-\d{2}", text)
    if match:
        return f"AY {match.group()}"
    return "General Document"


upload_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2500,
    chunk_overlap=300
)


def process_and_add_pdf(uploaded_file):
    os.makedirs(DATA_FOLDER, exist_ok=True)
    save_path = os.path.join(DATA_FOLDER, uploaded_file.name)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    reader = PdfReader(save_path)
    file_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            lines = text.split("\n")
            clean_lines = [line for line in lines if not is_noise_line(line)]
            clean_text = " ".join(" ".join(clean_lines).split())
            file_text += clean_text + "\n"

    year_label = detect_academic_year(file_text)
    new_chunks = upload_splitter.split_text(file_text)
    new_metadatas = [
        {"source": uploaded_file.name, "year_label": year_label}
        for _ in new_chunks
    ]

    db.add_texts(texts=new_chunks, metadatas=new_metadatas)
    db.persist()

    return len(new_chunks), year_label

# -----------------------
# STREAMLIT UI
# -----------------------
st.set_page_config(page_title="AskGitam", page_icon="🎓", layout="wide")

st.markdown("""
<style>
.app-header {
    padding: 1.1rem 1.4rem;
    border-radius: 14px;
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 55%, #3b82f6 100%);
    margin-bottom: 1.2rem;
}
.app-header h1 {
    color: white;
    font-size: 1.55rem;
    margin: 0;
}
.app-header p {
    color: #dbeafe;
    margin: 0.2rem 0 0 0;
    font-size: 0.92rem;
}
[data-testid="stChatMessage"] {
    border-radius: 14px;
    padding: 0.3rem 0.2rem;
}
.usage-pill {
    display: inline-block;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    background: #eff6ff;
    color: #1d4ed8;
    font-size: 0.82rem;
    font-weight: 600;
    border: 1px solid #bfdbfe;
}
.sidebar-section-title {
    font-weight: 700;
    font-size: 0.95rem;
    margin-bottom: 0.3rem;
}
.history-item {
    font-size: 0.85rem;
    padding: 0.35rem 0.5rem;
    border-radius: 8px;
    background: #f8fafc;
    margin-bottom: 0.35rem;
    border: 1px solid #e2e8f0;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="app-header">
  <h1>🎓 AskGitam</h1>
  <p>Your multilingual companion for everything GITAM — academic calendars, holidays, and more.</p>
</div>
""", unsafe_allow_html=True)

# -----------------------
# SESSION STATE INIT
# -----------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "generating" not in st.session_state:
    st.session_state.generating = False
if "gen_id" not in st.session_state:
    st.session_state.gen_id = 0

with st.sidebar:
    # -----------------------
    # ADMIN PANEL (password-gated, no daily limit)
    # -----------------------
    st.markdown('<div class="sidebar-section-title">🔐 Admin Panel</div>', unsafe_allow_html=True)
    entered_password = st.text_input("Admin password", type="password", label_visibility="collapsed", placeholder="Admin password")

    if entered_password and entered_password == ADMIN_PASSWORD:
        st.success("Access granted")
        uploaded_file = st.file_uploader("Upload a new PDF document", type="pdf")

        if uploaded_file is not None and st.button("Add to Knowledge Base"):
            with st.spinner("Processing and indexing document..."):
                num_chunks, year_label = process_and_add_pdf(uploaded_file)
            st.success(f"Added {num_chunks} chunks (detected {year_label}).")
    elif entered_password:
        st.error("Incorrect password")

    st.divider()

    # -----------------------
    # CHAT HISTORY (most recent first, like a browser history list)
    # -----------------------
    col_a, col_b = st.columns([3, 1])
    with col_a:
        st.markdown('<div class="sidebar-section-title">🕒 Chat History</div>', unsafe_allow_html=True)
    with col_b:
        if st.session_state.chat_history and st.button("🗑️", help="Clear chat history"):
            st.session_state.chat_history = []
            st.rerun()

    if st.session_state.chat_history:
        for idx, chat in enumerate(reversed(st.session_state.chat_history), start=1):
            q_preview = chat["question"]
            if len(q_preview) > 60:
                q_preview = q_preview[:57] + "..."
            st.markdown(f'<div class="history-item">{idx}. {q_preview}</div>', unsafe_allow_html=True)
    else:
        st.caption("No questions asked yet.")

# -----------------------
# MAIN CHAT AREA
# -----------------------
usage_log = load_usage_log()
questions_left = max(DAILY_QUESTION_LIMIT - usage_log["questions"], 0)
st.markdown(f'<span class="usage-pill">💬 {questions_left} question(s) left today</span>', unsafe_allow_html=True)
st.write("")

# Render the conversation so far, oldest first (newest at the bottom),
# matching the layout people expect from chat apps.
for chat in st.session_state.chat_history:
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(chat["question"])
    with st.chat_message("assistant", avatar="🎓"):
        st.markdown(chat["answer"])
        if chat.get("error_detail"):
            with st.expander("⚠️ Technical details (for debugging)"):
                st.code(chat["error_detail"])
        with st.expander("View Sources"):
            for i, (text, meta) in enumerate(chat["docs"]):
                label = meta.get("year_label", "Unknown")
                st.write(f"📄 Source {i + 1} — [{label}]")
                st.write(text)
                st.caption(f"Chunk length: {len(text)} characters")
                st.divider()

# -----------------------
# IN-PROGRESS RESPONSE (streaming + Stop button)
# -----------------------
if st.session_state.generating:
    holder = st.session_state.gen_result

    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(st.session_state.pending_question)

    with st.chat_message("assistant", avatar="🎓"):
        current_text = holder.get("text", "")
        st.markdown(current_text + ("▌" if not holder.get("done") else ""))
        if not holder.get("done"):
            if st.button("⏹️ Stop generating", key=f"stop_{st.session_state.gen_id}"):
                st.session_state.stop_event.set()

    if holder.get("done"):
        final_text = holder.get("text", "")
        if holder.get("error") and not final_text:
            final_text = "⚠️ Something went wrong while generating the answer. Please try again."
        if holder.get("stopped"):
            final_text += "\n\n*(response stopped by user)*"

        st.session_state.chat_history.append({
            "question": st.session_state.pending_question,
            "answer": final_text,
            "docs": st.session_state.pending_docs,
            "error_detail": holder.get("error")
        })
        increment_usage("questions")

        st.session_state.generating = False
        st.session_state.pending_question = None
        st.session_state.pending_docs = None
        st.rerun()
    else:
        time.sleep(0.35)
        st.rerun()

# -----------------------
# QUESTION INPUT
# -----------------------
try:
    query = st.chat_input("Ask your question...", disabled=st.session_state.generating)
except TypeError:
    # Older Streamlit versions don't support the `disabled` kwarg on chat_input
    query = None if st.session_state.generating else st.chat_input("Ask your question...")

if query and not st.session_state.generating:
    usage_log = load_usage_log()
    if usage_log["questions"] >= DAILY_QUESTION_LIMIT:
        st.warning(f"Daily question limit of {DAILY_QUESTION_LIMIT} reached. Please come back tomorrow.")
    else:
        context, combined_pairs = retrieve_context(query)
        prompt = build_prompt(query, context)

        result_holder = {"text": "", "done": False, "stopped": False, "error": None}
        stop_event = threading.Event()
        thread = threading.Thread(
            target=generate_worker,
            args=(prompt, result_holder, stop_event),
            daemon=True
        )
        thread.start()

        st.session_state.generating = True
        st.session_state.gen_result = result_holder
        st.session_state.stop_event = stop_event
        st.session_state.pending_question = query
        st.session_state.pending_docs = combined_pairs
        st.session_state.gen_id += 1
        st.rerun()