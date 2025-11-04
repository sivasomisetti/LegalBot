import streamlit as st
import os
import json
import numpy as np
from google import genai
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import pandas as pd
import db_manager as db

# ==============================================================
# CONFIGURATION
# ==============================================================
load_dotenv()

try:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
except Exception as e:
    st.error(f"FATAL ERROR: Could not initialize Gemini client. {e}")
    client = None

MODEL_NAME = "gemini-2.5-flash"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
VECTOR_DB_FILE = "legal_vector_db.json"
NUM_RAG_RESULTS = 3
USERNAME_GUEST = "unauthenticated_user"
NAME_GUEST = "Guest"

# ==============================================================
# PAGE CONFIGURATION + THEME
# ==============================================================
st.set_page_config(page_title="⚖️ LegalBot", layout="wide")

st.markdown("""
<style>
[data-testid="stAppViewContainer"],
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stBottomBlockContainer"] {
    background: linear-gradient(180deg, #0B1A3C 0%, #1E3A8A 100%) !important;
    color: #E2E8F0 !important;
}

[data-testid="stHeader"] {
    box-shadow: none !important;
    height: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
}

[data-testid="stSidebar"] {
    background: #0D1B38 !important;
    color: #F8FAFC !important;
    border-right: 1px solid rgba(255,255,255,0.1);
}
[data-testid="stSidebar"] * {
    color: #F1F5F9 !important;
}

.reopen-btn {
    position: fixed;
    top: 20px;
    left: 20px;
    background: #2563EB;
    color: white;
    border: none;
    border-radius: 50%;
    width: 42px;
    height: 42px;
    font-size: 20px;
    cursor: pointer;
    box-shadow: 0 4px 10px rgba(0,0,0,0.3);
    z-index: 100;
    display: none;
}
.reopen-btn:hover { background: #1D4ED8; }

h1, h2, h3 {
    color: #F8FAFC !important;
    font-weight: 600;
}

.chat-container {
    max-width: 95%;
    padding: 1rem 2rem;
    margin: auto;
}

.user-msg, .bot-msg {
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin: 1rem 0;
    font-size: 15px;
    line-height: 1.6;
    width: fit-content;
    display: inline-block;
}

.user-msg {
    background: linear-gradient(135deg, #2563EB 0%, #1E40AF 100%);
    color: #F8FAFC;
    margin-left: auto;
    float: right;
    clear: both;
    box-shadow: 0 3px 8px rgba(0,0,0,0.3);
}

.bot-msg {
    background-color: rgba(255,255,255,0.08);
    color: #F1F5F9;
    width: 90%;
    float: left;
    clear: both;
    border-left: 3px solid #60A5FA;
    padding-left: 1.5rem;
    box-shadow: 0 2px 6px rgba(0,0,0,0.2);
}

.stChatInput textarea {
    background: rgba(255,255,255,0.12) !important;
    border: 1px solid rgba(255,255,255,0.3) !important;
    border-radius: 14px !important;
    color: #F8FAFC !important;
    padding: 0.8rem 1rem !important;
}
.stChatInput textarea::placeholder {
    color: #CBD5E1 !important;
}

button[kind="primary"] {
    background-color: #2563EB !important;
    color: white !important;
    border-radius: 8px !important;
}
button[kind="primary"]:hover {
    background-color: #1D4ED8 !important;
}

[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.08) !important;
    border: 1px dashed rgba(255,255,255,0.3) !important;
    border-radius: 12px;
    padding: 0.8rem;
}
</style>

<script>
window.onload = function() {
    const reopenBtn = document.querySelector('.reopen-btn');
    const sidebar = parent.document.querySelector('[data-testid="stSidebar"]');

    if (sidebar && reopenBtn) {
        const observer = new MutationObserver(() => {
            if (sidebar.style.display === 'none' || sidebar.offsetWidth === 0) {
                reopenBtn.style.display = 'block';
            } else {
                reopenBtn.style.display = 'none';
            }
        });
        observer.observe(sidebar, { attributes: true, attributeFilter: ['style'] });
    }
};

function reopenSidebar() {
    const sidebar = parent.document.querySelector('[data-testid="stSidebar"]');
    if (sidebar) sidebar.style.display = 'block';
}
</script>
""", unsafe_allow_html=True)

st.markdown('<button class="reopen-btn" onclick="reopenSidebar()">➡️</button>', unsafe_allow_html=True)

# ==============================================================
# DATABASE + MODEL UTILS
# ==============================================================
@st.cache_resource
def load_vector_db():
    if not os.path.exists(VECTOR_DB_FILE):
        st.error("Vector DB not found.")
        return []
    with open(VECTOR_DB_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_resource
def load_local_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)

def get_embedding_local(text: str):
    return load_local_embedding_model().encode(text)

def search_relevant_sections_semantic(user_query: str, db_data: List[Dict]):
    if not db_data:
        return []
    query_embedding = get_embedding_local(user_query)
    sims = cosine_similarity(
        [query_embedding],
        [np.array(item["embedding"]) for item in db_data]
    )[0]
    top_k = np.argsort(sims)[::-1][:NUM_RAG_RESULTS]
    return [(db_data[i]["section_number"], db_data[i]["text"]) for i in top_k]

def generate_llm_response(prompt: str, results: List[Tuple[str, str]]) -> str:
    """
    Generate a richer, well-explained legal response.
    This version produces 2–4 paragraphs of clear and detailed explanation for every query.
    """
    if client is None:
        return "⚠️ Gemini not initialized."

    # Build contextual background from retrieved sections
    context = "\n\n".join([f"Section {s}: {t}" for s, t in results])

    instruction = (
        "You are LegalBot, an expert in Indian law (Bharatiya Nyaya Sanhita, 2023). "
        "Provide a detailed, clear, and natural explanation in about 3–5 paragraphs. "
        "Your response should:\n"
        "1. Explain the relevant law in plain language.\n"
        "2. Include key legal definitions or penalties (if available).\n"
        "3. Give practical guidance or real-world examples.\n"
        "4. Mention the referenced sections naturally at the end.\n\n"
        "Avoid being too brief — ensure the user understands the concept fully."
    )

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=f"{instruction}\n\nContext:\n{context}\n\nQuestion:\n{prompt}"
        )
        reply = response.text.strip()

        if results:
            reply += "\n\n**📚 References:** " + ", ".join(f"Section {s}" for s, _ in results)

        return reply

    except Exception as e:
        return f"⚠️ Error generating response: {e}"

# ==============================================================
# MAIN APP
# ==============================================================
def main_app_interface():
    st.title("⚖️ LegalBot: AI-Powered Reference System")

    # Sidebar
    st.sidebar.markdown(f"### 👋 Welcome, {NAME_GUEST}")
    st.sidebar.info("Use the options below to explore the system.")
    db_data = load_vector_db()

    if "view_mode" not in st.session_state:
        st.session_state.view_mode = "chat"

    if st.sidebar.button("💬 Chat Interface"):
        st.session_state.view_mode = "chat"
    if st.sidebar.button("📝 Review History"):
        st.session_state.view_mode = "logs"

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📤 Upload Document")
    uploaded_file = st.sidebar.file_uploader("Upload File", type=['pdf','docx','txt'])
    uploaded_text = f"File Context: {uploaded_file.name}" if uploaded_file else ""

    # LOG VIEW
    if st.session_state.view_mode == "logs":
        conn = db.create_connection()
        if conn:
            df = pd.read_sql("SELECT * FROM feedback", conn)
            st.dataframe(df)
            conn.close()
        else:
            st.warning("No logs found.")
        return

    # CHAT INTERFACE
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    if "messages" not in st.session_state:
        st.session_state.messages = [{
            "role": "assistant",
            "content": "👩‍⚖️ Hello! I’m LegalBot. Ask me some question."
        }]

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"<div class='user-msg'>{msg['content']}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='bot-msg'>{msg['content']}</div>", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    prompt = st.chat_input("Type your legal question here...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.spinner("Analyzing legal statutes..."):
            results = search_relevant_sections_semantic(prompt, db_data)
            response = generate_llm_response(prompt, results)
            st.session_state.messages.append({"role": "assistant", "content": response})
            db.log_interaction(USERNAME_GUEST, prompt, response, results)
            st.rerun()

# ==============================================================
# ENTRY POINT
# ==============================================================
if __name__ == "__main__":
    if not os.path.exists(db.DATABASE_FILE):
        conn = db.create_connection()
        if conn:
            db.create_tables(conn)
            conn.close()
    main_app_interface()
