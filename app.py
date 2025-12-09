import streamlit as st
import os
import json
import numpy as np
import time
from google import genai
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import pandas as pd
import db_manager as db
import random
import streamlit.components.v1 as components
import base64

# ==============================================================
# CONFIGURATION
# ==============================================================
load_dotenv()
# Set Streamlit's default theme to dark for best results with custom CSS
st.set_page_config(page_title="⚖️ LegalBot", layout="wide", initial_sidebar_state="expanded")

# Model selection - using flash-lite for resilience
MODEL_NAME = 'gemini-2.5-flash-lite' 
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
VECTOR_DB_FILE = "legal_vector_db.json"
NUM_RAG_RESULTS = 3
IDLE_TIMEOUT_SECONDS = 3600  # 60 minutes * 60 seconds

# Initialize Gemini client
try:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
except Exception:
    client = None

# Placeholder path for robot image (if used in the CSS/HTML)
ROBOT_LOCAL_PATH = "/Users/ajay/Desktop/chatbot/assets/robo.png" 

# Utility function for base64 encoding images (required by the HTML snippet in show_auth_page)
def image_to_data_uri(path: str) -> str:
    if not os.path.exists(path):
        return ""
    mime = "image/png"
    if path.lower().endswith((".jpg", ".jpeg")):
        mime = "image/jpeg"
    with open(path, "rb") as f:
        enc = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{enc}"


# ==============================================================
# PAGE STYLE (Optimized for Dark Theme)
# ==============================================================
st.markdown("""
<style>
/* Page gradient - FINAL CORRECTED DARK SCHEME */
[data-testid="stAppViewContainer"] {
  background: linear-gradient(180deg,#000000 0%, #041428 45%, #000000 100%) !important;
  color: #EAF8FF !important;
}
[data-testid="stHeader"] { box-shadow: none !important; height: 0 !important; background-color: transparent; }

/* Sidebar - Professional & Dark */
[data-testid="stSidebar"] {
    background-color: #041428 !important; 
    padding-top: 20px; 
    min-width: 250px !important; 
    border-right: 1px solid rgba(255,255,255,0.1);
}
[data-testid="stSidebar"] * { color: #F1F5F9 !important; }


/* Style for buttons within the sidebar */
[data-testid="stSidebar"] .stButton>button {
    text-align: left;
    background: rgba(255,255,255,0.03) !important;
    border: none !important;
    width: 100%;
    padding: 10px 15px !important;
    margin-bottom: 5px;
    color: #EAF8FF !important; 
    font-weight: 600 !important;
}
[data-testid="stSidebar"] .stButton>button:hover {
    background: rgba(255,255,255,0.05) !important;
    box-shadow: 0 0 10px rgba(59, 130, 246, 0.3) !important; 
    transform: none !important;
    -webkit-transform: none !important;
}

/* Style for primary button in sidebar */
[data-testid="stSidebar"] .stButton button[kind="primary"] {
    background-color: #3b82f6 !important; 
    color: white !important;
    border-color: #3b82f6 !important;
}
[data-testid="stSidebar"] .stButton button[kind="primary"]:hover {
    background-color: #2563eb !important;
}


/* Title alignment and position (Chat Interface) */
.main-app-title {
    font-size: 38px;
    font-weight: 800;
    margin-top: 0px !important; 
    margin-bottom: 20px;
    text-align: left !important; 
    padding-left: 0rem !important; 
    width: 100%;
}

/* --- CHAT INTERFACE BUTTON ANIMATIONS --- */
/* For 'View Cited Sections' and 'Ask a Follow-up' */
div[data-testid*="stHorizontalBlock"] > div > div > button[data-testid*="_view_refs"],
div[data-testid*="stHorizontalBlock"] > div > div > button[data-testid*="_follow_up"] {
    background: rgba(59, 130, 246, 0.15) !important; 
    color: #93c5fd !important; 
    border: 1px solid rgba(59, 130, 246, 0.4) !important;
    transition: all 0.2s ease-in-out;
}

div[data-testid*="stHorizontalBlock"] > div > div > button[data-testid*="_view_refs"]:hover,
div[data-testid*="stHorizontalBlock"] > div > div > button[data-testid*="_follow_up"]:hover {
    background: rgba(59, 130, 246, 0.3) !important;
    box-shadow: 0 0 12px rgba(59, 130, 246, 0.6) !important;
    -webkit-transform: translateY(-2px); 
    transform: translateY(-2px); 
}

/* For feedback buttons (👍, 👎) */
div[data-testid*="stHorizontalBlock"] > div > div > button[data-testid*="_like"],
div[data-testid*="stHorizontalBlock"] > div > div > button[data-testid*="_dislike"] {
    background: rgba(255,255,255,0.05) !important;
    color: #EAF8FF !important;
    transition: all 0.2s ease-in-out;
}

div[data-testid*="stHorizontalBlock"] > div > div > button[data-testid*="_like"]:hover,
div[data-testid*="stHorizontalBlock"] > div > div > button[data-testid*="_dislike"]:hover {
    background: rgba(255,255,255,0.15) !important;
    box-shadow: 0 0 10px rgba(255,255,255,0.3) !important;
    -webkit-transform: scale(1.1); 
    transform: scale(1.1); 
}
</style>
""",
    unsafe_allow_html=True,
)

# 3. Embed the persistent background once globally (Retained for visual appeal)
animation_css = """
<style>
.particles-container {
    position: fixed; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none;
    z-index: -100 !important; overflow: hidden; 
}
.particle {
    position: absolute; width: 2px; height: 2px; background: rgba(255, 255, 255, 0.6);
    border-radius: 50%; opacity: 0; box-shadow: 0 0 4px rgba(255, 255, 255, 0.7);
    animation: moveParticle linear infinite; -webkit-animation: moveParticle linear infinite;
}
.bg-bubble {
    position: absolute; border-radius: 50%; opacity: 0.2; filter: blur(20px); z-index: -99 !important;
    background: rgba(59, 130, 246, 0.1); 
    animation: pulse 15s ease-in-out infinite alternate; -webkit-animation: pulse 15s ease-in-out infinite alternate;
}
.b1 { width: 300px; height: 300px; top: 10%; left: 5%; } .b2 { width: 450px; height: 450px; top: 60%; left: 80%; } .b3 { width: 200px; height: 200px; top: 70%; left: 15%; }

@keyframes moveParticle {
    0% {opacity: 0; transform: translate(0, 0);} 10% {opacity: 0.7;} 90% {opacity: 0.7;}
    100% {opacity: 0; transform: translate(var(--x-end), var(--y-end));}
}
@-webkit-keyframes moveParticle {
    0% {opacity: 0; -webkit-transform: translate(0, 0);} 10% {opacity: 0.7;} 90% {opacity: 0.7;}
    100% {opacity: 0; -webkit-transform: translate(var(--x-end), var(--y-end));}
}

@keyframes pulse {
    from { transform: scale(0.9); opacity: 0.15; } to { transform: scale(1.1); opacity: 0.25; }
}
@-webkit-keyframes pulse {
    from { -webkit-transform: scale(0.9); opacity: 0.15; } to { -webkit-transform: scale(1.1); opacity: 0.25; }
}
</style>
"""

# 2. Define the dynamic parts (particles)
bubble_html_content = '<div class="bg-bubble b1"></div><div class="bg-bubble b2"></div><div class="bg-bubble b3"></div>'
particles_html_content = []
num_particles = 150
for i in range(num_particles):
    start_x = random.randint(0, 100)
    start_y = random.randint(0, 100)
    end_x = random.randint(-80, 80)
    end_y = random.randint(-80, 80)
    duration = random.uniform(15, 30)
    delay = random.uniform(0, 25)
    particle_style = (
        f"top: {start_y}%; left: {start_x}%; "
        f"animation-duration: {duration:.2f}s; "
        f"animation-delay: {delay:.2f}s; "
        f"--x-end: {end_x}px; --y-end: {end_y}px;"
    )
    particles_html_content.append(f'<div class="particle" style="{particle_style}"></div>')

particles_container_content = '<div class="particles-container">' + "".join(particles_html_content) + '</div>'

# 3. Embed the persistent background once globally
components.html(animation_css + bubble_html_content + particles_container_content, height=0, width=0)


# ==============================================================
# SESSION AND LOGOUT MANAGEMENT (FIX)
# ==============================================================
def check_session_timeout():
    if st.session_state.get('authenticated', False):
        last_active = st.session_state.get('last_active_time', time.time())
        idle_time = time.time() - last_active
        
        if idle_time > IDLE_TIMEOUT_SECONDS:
            st.session_state.authenticated = False
            st.session_state.clear()
            st.warning("Session timed out due to 60 minutes of inactivity. Please log in again.")
            st.rerun()
        else:
            # Update last active time on every run/refresh
            st.session_state.last_active_time = time.time()
            
            # **FIX:** Ensure user data needed for display persists after refresh
            # This prevents instant logout as long as 'authenticated' is True
            if 'username' not in st.session_state or 'name' not in st.session_state:
                 user = db.get_user(st.session_state.get('username'))
                 if user:
                     st.session_state.name = user['name']
                 else:
                     st.session_state.authenticated = False
                     st.session_state.clear()
                     st.rerun()


# ==============================================================
# LLM UTILITY: GENERATE SUGGESTION FOR UPLOADED DOC
# ==============================================================
# (Content remains the same as user provided)
def generate_suggestion(content: str) -> str:
    """
    Uses the LLM to generate a suggested question based on the document content.
    """
    if client is None:
        return "Suggest a question for the document."
    
    instruction = (
        "Analyze the provided legal document content briefly (1-2 sentences). "
        "Based on its topic, formulate a single, relevant, and concise question that a user "
        "would likely ask LegalBot about the document. DO NOT answer the question. Only provide the question text."
    )
    
    trimmed_content = content[:1500] 

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash", 
            contents=f"{instruction}\n\nDocument Content:\n{trimmed_content}"
        )
        return response.text.strip().replace('"', '')
    except Exception:
        return "What is the key legal issue addressed in this uploaded document?"


# ==============================================================
# DATABASE + EMBEDDINGS UTILITIES
# ==============================================================
@st.cache_resource
def load_vector_db():
    if not os.path.exists(VECTOR_DB_FILE):
        return []
    try:
        with open(VECTOR_DB_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        st.error(f"Error reading {VECTOR_DB_FILE}. Please run create_embeddings.py again.")
        return []


@st.cache_resource
def load_local_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def get_embedding_local(text: str):
    return load_local_embedding_model().encode(text)


def search_relevant_sections_semantic(user_query: str, db_data: List[Dict]):
    if not db_data:
        return []
    query_embedding = get_embedding_local(user_query)
    sims = cosine_similarity([query_embedding], [np.array(item["embedding"]) for item in db_data])[0]
    top_k = np.argsort(sims)[::-1][:NUM_RAG_RESULTS]
    return [(db_data[i].get("section_number", f"N/A-{i}"), db_data[i].get("text", "")) for i in top_k]


def generate_llm_response(prompt: str, results: List[Tuple[str, str]]) -> str:
    """
    Gemini wrapper with retry/backoff. Preserves prior behaviour.
    """
    if client is None:
        st.session_state.last_references = []
        return "⚠️ Gemini client not initialized. Showing retrieved sections below.\n\n" + \
               "\n\n".join([f"**Section {s}:** {t[:400]}..." for s, t in results])

    context = "\n\n".join([f"Section {s}: {t}" for s, t in results])
    instruction = (
        "You are LegalBot, an expert in Indian law (Bharatiya Nyaya Sanhita, 2023). "
        "Provide a concise, user-friendly answer (3 short paragraphs) and reference the sections where appropriate."
    )

    base_delay = 2
    max_attempts = 5
    st.session_state.last_references = []

    for attempt in range(max_attempts):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=f"{instruction}\n\nContext:\n{context}\n\nQuestion:\n{prompt}"
            )
            reply = response.text.strip()
            if results:
                st.session_state.last_references = [s for s, _ in results]
                reply += "\n\n**📚 References:** " + ", ".join(f"Section {s}" for s, _ in results)
            return reply
        except Exception as e:
            emsg = str(e)
            if "503" in emsg or "UNAVAILABLE" in emsg or "429" in emsg:
                if attempt < max_attempts - 1:
                    wait_time = (base_delay * (2 ** attempt)) + random.uniform(0, 2)
                    st.warning(f"Service busy — retrying in {wait_time:.1f}s (attempt {attempt+2}/{max_attempts})")
                    time.sleep(wait_time)
                    continue
                else:
                    break
            if "NOT_FOUND" in emsg or "404" in emsg:
                return "⚠️ The chosen Gemini model is not available for your account. Showing retrieved sections below.\n\n" + \
                       "\n\n".join([f"**Section {s}:** {t[:400]}..." for s, t in results])
            break

    fallback = "⚠️ Gemini servers temporarily unavailable. Showing retrieved legal references:\n\n"
    fallback += "\n\n".join([f"**Section {s}:** {t[:400]}..." for s, t in results])
    return fallback

# ==============================================================
# Quick action & feedback helpers 
# ==============================================================
def add_quick_action_buttons(key_prefix: str):
    st.markdown('<div style="width:95%; margin-left:1.5rem; display:flex; gap: 10px; margin-top: 10px;">', unsafe_allow_html=True)
    refs = st.session_state.get("last_references", [])
    if refs:
        if st.button("View Cited Sections", key=f"{key_prefix}_view_refs"):
            handle_quick_action("view_refs")
        if st.button("Ask a Follow-up", key=f"{key_prefix}_follow_up"):
            handle_quick_action("follow_up")
    st.markdown('</div>', unsafe_allow_html=True)


def add_feedback_buttons(username: str, user_q: str, bot_a: str, results: List, key_prefix: str):
    st.markdown('<div style="width: 90%; float: left; clear: both; margin-left: 1.5rem; padding-bottom: 1rem; display:flex; gap: 5px;">', unsafe_allow_html=True)
    if st.button("👍", key=f"{key_prefix}_like"):
        db.log_interaction(username, user_q, bot_a, results, rating=1)
        st.toast("Thanks — feedback logged!", icon="✅")
    if st.button("👎", key=f"{key_prefix}_dislike"):
        db.log_interaction(username, user_q, bot_a, results, rating=0)
        st.toast("Feedback logged — we'll review.", icon="❌")
    st.markdown('</div>', unsafe_allow_html=True)

def handle_quick_action(action: str):
    if action == "new_query":
        if "messages" in st.session_state:
            st.session_state.messages = []
        # Clear document session states as well when starting a new query
        st.session_state.uploaded_file_data = None
        st.session_state.uploaded_file_name = None
        st.session_state.suggested_prompt = None
        st.session_state.view_mode = "chat"
    elif action == "view_refs":
        st.toast("Viewing references functionality not implemented yet!", icon="ℹ️")
    elif action == "follow_up":
        st.toast("Follow-up button clicked!", icon="💬")
    st.rerun()

# ==============================================================
# Authentication Form Rendering Function
# ==============================================================
# (Content remains the same as user provided)
def render_auth_form(default_mode: str):
    st.title("⚖️ LegalBot Authentication")
    
    default_index = 1 if default_mode == "register" else 0
    
    mode = st.radio("Select Mode:", ["🔐 Login", "👤 Register"], horizontal=True, index=default_index, key="auth_mode_radio")
    
    username = st.text_input("Username (Email)", key="auth_user")
    password = st.text_input("Password", type="password", key="auth_pass")
    fullname = None
    
    if mode == "👤 Register":
        fullname = st.text_input("Full name", key="auth_full")
    
    col_auth_btns = st.columns(2)
    with col_auth_btns[0]:
        if st.button("Continue", key="auth_continue"):
            if mode == "👤 Register":
                if not username or not password or not fullname:
                    st.warning("Please fill all fields.")
                elif db.get_user(username):
                    st.error("User already exists.")
                elif db.add_user(username, fullname, password):
                    st.success("Registered! Please login.")
                    st.query_params['section'] = 'auth_login' 
                    st.rerun()
                else:
                    st.error("Registration failed. Check database logs.")
            else:
                if db.verify_user(username, password):
                    st.session_state.authenticated = True
                    st.session_state.username = username
                    st.session_state.name = db.get_user(username)["name"]
                    st.session_state.last_active_time = time.time() # Start timer on successful login
                    
                    if 'section' in st.query_params: 
                        st.query_params.pop('section')
                        
                    st.rerun() 
                else:
                    st.error("Invalid username or password.")
    
    with col_auth_btns[1]:
        if st.button("Close", key="auth_close"):
            st.query_params.pop('section', None) 
            st.rerun()


# ==============================================================
# MAIN PAGE RENDERING (Home/Features/Solutions - Public View)
# ==============================================================
# (Content remains the same as user provided, only the auth check is fixed in the flow)
def show_auth_page():
    
    # --- TOP NAVIGATION BAR (Stable Native Buttons) ---
    nav_col1, nav_col2, nav_col3, nav_col4, nav_col5 = st.columns([0.15, 0.15, 0.25, 0.25, 0.20])

    with nav_col1:
        st.markdown('<div class="brand">⚖️ LegalBot</div>', unsafe_allow_html=True)

    with nav_col2:
        if st.button("Features", key="nav_features"):
            st.query_params['section'] = 'features'
            st.rerun()

    with nav_col3:
        if st.button("Legal Solutions", key="nav_solutions"):
            st.query_params['section'] = 'solutions'
            st.rerun()
            
    with nav_col4:
        if st.button("Use Cases", key="nav_usecases"):
            st.query_params['section'] = 'usecases'
            st.rerun()

    with nav_col5:
        col_auth_links = st.columns([0.5, 0.5])
        with col_auth_links[0]:
            if st.button("Log In", key="nav_login"):
                st.query_params['section'] = 'auth_login'
                st.rerun()
        with col_auth_links[1]:
            if st.button("Sign Up", key="nav_signup"):
                st.query_params['section'] = 'auth_register'
                st.rerun()

    st.markdown("---") 

    query_params = st.query_params
    current_section = query_params.get('section', 'home')

    if current_section.startswith('auth_'):
        mode = current_section.split('_')[1] 
        st.markdown('<div class="section-container">', unsafe_allow_html=True)
        render_auth_form(mode)
        st.markdown('</div>', unsafe_allow_html=True)
        return 

    if current_section == "home":
        
        left_col, right_col = st.columns([1.0, 0.9], gap="large")

        with left_col:
            st.markdown('<div class="hero-left">', unsafe_allow_html=True)
            st.markdown('<div class="h-title">AI-Powered<br/>Legal Assistant</div>', unsafe_allow_html=True)
            st.markdown('<div class="h-desc">✅ Ask questions, get legal information, and understand documents — all in seconds.</div>', unsafe_allow_html=True)
            st.markdown('<div class="features">', unsafe_allow_html=True)
            st.markdown('<div class="feature-item">💬 Get simple answers to your legal questions.</div>', unsafe_allow_html=True)
            st.markdown('<div class="feature-item">📊 Quickly summarize any legal document.</div>', unsafe_allow_html=True)
            st.markdown('<div class="feature-item">🤖 Instant AI-powered legal insights.</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

            colA, colB = st.columns([0.3, 0.3])
            with colA:
                if st.button("Try LegalBot", key="cta_try"):
                    st.query_params['section'] = 'auth_register'
                    st.rerun()
            with colB:
                if st.button("Learn More", key="cta_learn"):
                    st.query_params['section'] = 'features'
                    st.rerun() 
            st.markdown('</div>', unsafe_allow_html=True)

        with right_col:
            img_data_uri = image_to_data_uri(ROBOT_LOCAL_PATH)
            img_url = img_data_uri

            # Robot HTML with floatY animation (Centered vertically)
            robot_html = f"""
            <div style="width:420px;height:520px;border-radius:18px;overflow:hidden;
                background: linear-gradient(180deg, rgba(255,255,255,0.015), rgba(255,255,255,0.01));
                box-shadow: 0 16px 48px rgba(2,6,30,0.6);
                display:flex;align-items:center;justify-content:center;padding:12px;
                margin: auto;
                ">
                
                {"<div style='color:#dbeeff;text-align:center;padding:20px;'>Robot image not found<br>Place robo.png in assets folder</div>" if not img_url else f'<img src="{img_url}" style="max-width:92%; max-height:92%; object-fit:contain; display:block; transform-origin:center bottom; filter: drop-shadow(0 20px 40px rgba(6,20,60,0.45)); animation: floatY 4.8s ease-in-out infinite;" alt="LegalBot robot"/>'}
            </div>
            """
            components.html(robot_html, height=560, scrolling=False)
            
        st.markdown('</div>', unsafe_allow_html=True) 
        
    else:
        st.markdown('<div class="section-container">', unsafe_allow_html=True)
        
        if current_section == "features":
            st.markdown("## ✨ Core Features of LegalBot", unsafe_allow_html=True)
            st.markdown("---")
            st.markdown("""
            <div class="section-item">
                <h4>🧠 Instant Legal Q&A</h4>
                <p>Get accurate, plain-language answers to complex legal questions instantly. LegalBot analyzes the Bharatiya Nyaya Sanhita, 2023, providing clear summaries without the jargon.</p>
            </div>
            <div class="section-item">
                <h4>📄 Document Analysis & Summarization</h4>
                <p>Upload large legal texts, contracts, or petitions. LegalBot quickly provides concise, actionable summaries, highlighting key clauses, risks, and obligations.</p>
            </div>
            <div class="section-item">
                <h4>🔗 Accurate Statute Referencing</h4>
                <p>Every answer is grounded in verifiable sources. We provide direct citations and links to the relevant sections of the legislation, ensuring reliability and trust.</p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(f'<p style="text-align:center;"><a href="?" style="color:#3b82f6; font-weight:700; text-decoration:none;">← Back to Home</a></p>', unsafe_allow_html=True)
            
        elif current_section == "solutions":
            st.markdown("## 📚 Legal Solutions & Use Cases", unsafe_allow_html=True)
            st.markdown("---")
            st.markdown("""
            <div class="section-item">
                <h4>💼 For Legal Professionals</h4>
                <p>Speed up preliminary research, quickly find section numbers, and generate first drafts for non-contentious clauses in contracts and notices.</p>
            </div>
            <div class="section-item">
                <h4>🎓 For Students & Academics</h4>
                <p>Simplify dense legal texts, create detailed study guides based on specific sections, and generate comparative summaries between old and new statutes.</p>
            </div>
            <div class="section-item">
                <h4>🏢 For Small Businesses</h4>
                <p>Gain a fundamental understanding of regulatory compliance, generate basic internal policy drafts, and verify standard legal terminology in vendor agreements.</p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(f'<p style="text-align:center;"><a href="?" style="color:#3b82f6; font-weight:700; text-decoration:none;">← Back to Home</a></p>', unsafe_allow_html=True)

        elif current_section == "usecases":
            st.markdown("## 🎯 Detailed Use Cases", unsafe_allow_html=True)
            st.markdown("---")
            st.markdown("""
            <div class="section-item">
                <h4>Scenario: Property Dispute</h4>
                <p>A user can ask, "What are the legal steps for resolving a boundary dispute under the new Indian laws?" LegalBot provides a step-by-step procedure and cites the relevant sections concerning property damage or trespassing.</p>
            </div>
            <div class="section-item">
                <h4>Scenario: Corporate Compliance</h4>
                <p>A business owner asks, "What are the new penalties for non-compliance with data privacy laws?" LegalBot retrieves and summarizes the specific penal provisions from the relevant code.</p>
            </div>
            <div the="section-item">
                <h4>Scenario: Academic Research</h4>
                <p>A student asks, "Compare the definition of 'thief' in the old IPC versus the new Bharatiya Nyaya Sanhita." LegalBot generates a comparative table or summary based on both legislative texts.</p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(f'<p style="text-align:center;"><a href="?" style="color:#3b82f6; font-weight:700; text-decoration:none;">← Back to Home</a></p>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)
        if 'section' in st.query_params:
             st.query_params.pop('section')


# ==============================================================
# MAIN APP INTERFACE (chat + profile panel) 
# ==============================================================
def main_app_interface():
    # --- Session Timeout Check ---
    check_session_timeout()
    # --- End Session Timeout Check ---
    
    username = st.session_state.get("username", "Unknown")
    name = st.session_state.get("name", username)
    user_data = db.get_user(username)
    
    # 1. SIDEBAR CONTENT (Using native st.sidebar)
    with st.sidebar:
        st.header(f"👋 Welcome, {name}") 
        
        with st.expander("👤 User Details", expanded=False):
            st.write(f'**Name:** {user_data.get("name", "N/A")}')
            st.write(f'**Email:** {username}')
            last_active = user_data.get("last_active", "N/A") 
            st.write(f'**Last Active:** {last_active}')
            
        
        st.subheader("💬 AI Legal Workflow") 
        
        if st.button("⚖️ Current Chat", key="current_chat_mode_sidebar", use_container_width=True):
            st.session_state.view_mode = "chat"
            st.rerun() 
            
        if st.button("⏱️ Review History", key="review_history_mode_sidebar", use_container_width=True):
            st.session_state.view_mode = "logs"
            st.rerun() 
            
        if st.button("➕ New Query", key="new_query_mode_sidebar", type="primary", use_container_width=True):
            handle_quick_action("new_query")

        st.markdown("---")
        st.subheader("🗂️ Document Vault") 
        
        # --- DOCUMENT UPLOADER FIX ---
        uploaded_file = st.file_uploader(
            "Upload File for Analysis", 
            type=['pdf','docx','txt'], 
            help="Limit 200MB per file", 
            key="doc_vault_uploader"
        )
        
        # FIX: Check if a NEW file was uploaded or if the session state is empty
        if uploaded_file is not None:
            # Check if the file is new or if content was lost on refresh
            if st.session_state.get('uploaded_file_name') != uploaded_file.name or \
               st.session_state.get('uploaded_file_data') is None:
                
                # Store the file data and name in session state (File reading fix)
                try:
                    # Read content as bytes, then decode if needed (Streamlit handles file contents consistently)
                    file_bytes = uploaded_file.read()
                    
                    # Store bytes or string representation needed for LLM
                    st.session_state.uploaded_file_data = file_bytes.decode("utf-8") 
                    st.session_state.uploaded_file_name = uploaded_file.name
                    
                    # Generate suggestion based on the content
                    st.session_state.suggested_prompt = generate_suggestion(st.session_state.uploaded_file_data)
                    st.info(f"File '{uploaded_file.name}' loaded. Suggested question ready.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not read file: {e}")
                    st.session_state.uploaded_file_data = None
                    st.session_state.uploaded_file_name = None
                    
        # Display current uploaded file status
        if st.session_state.get('uploaded_file_name'):
             st.success(f"File loaded: {st.session_state.uploaded_file_name}")
        else:
             st.info("No file currently loaded for RAG.")

        # --- END DOCUMENT UPLOADER FIX ---

        st.markdown("---")
        if st.button("🚪 Logout", key="logout_sidebar_bottom", use_container_width=True):
            st.session_state.authenticated = False
            st.session_state.clear()
            st.rerun()


    # 2. MAIN CONTENT AREA (Title, Chat, Input)
    
    # Header Row: Title
    title_col1, title_col2 = st.columns([0.05, 0.95])
    
    with title_col2:
        st.markdown('<div class="main-app-title">⚖️ LegalBot: AI-Powered Reference System</div>', unsafe_allow_html=True)

    st.markdown("---") 
    
    db_data = load_vector_db()
    if "view_mode" not in st.session_state:
        st.session_state.view_mode = "chat"
    if "last_references" not in st.session_state:
        st.session_state.last_references = []

    
    # --- MAIN CONTENT SWITCHING ---
    if st.session_state.view_mode == "logs":
        st.subheader("📜 Your Previous Interactions")
        conn = db.create_connection()
        if conn:
            try:
                df = pd.read_sql(
                    """
SELECT
    timestamp,
    query,
    response_snippet,
    retrieved_sections,
    rating
FROM feedback
WHERE username = ?
ORDER BY timestamp DESC
""",
                    con=conn,
                    params=(username,)
                )

                if df.empty:
                    st.info("You haven't logged any interactions yet.")
                else:

                    def parse_sections(json_str):
                        if not json_str:
                            return "N/A"
                        try:
                            # Handling different formats that might have been stored
                            data = json.loads(json_str) 
                            if not isinstance(data, list):
                                return "N/A" # Skip if format is not list
                            
                            out = []
                            for item in data:
                                if isinstance(item, str):
                                    out.append(item)
                                elif isinstance(item, (list, tuple)) and len(item) > 0:
                                    out.append(str(item[0]))
                                elif isinstance(item, dict) and "section_number" in item:
                                    out.append(str(item["section_number"]))
                            return ", ".join(out) if out else "N/A"
                        except:
                            # Fallback if parsing fails (e.g., malformed JSON)
                            return json_str 

                    df["Time"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M")
                    df["User Query"] = df["query"].astype(str).str.slice(0, 120) + "..."
                    df["Bot Response"] = df["response_snippet"].astype(str).str.slice(0, 120) + "..."
                    df["Relevant Sections"] = df["retrieved_sections"].apply(parse_sections)
                    df["Rating"] = df["rating"].apply(
                        lambda x: "👍 Helpful" if x == 1 else ("👎 Needs Review" if x == 0 else "N/A")
                    )

                    st.dataframe(
                        df[["Time", "User Query", "Bot Response", "Relevant Sections", "Rating"]],
                        use_container_width=True
                    )

            except Exception as e:
                st.error(f"Could not load history: {e}")
            finally:
                conn.close()

        
    else: # st.session_state.view_mode == "chat"
        # Chat interface
        st.markdown('<div style="max-width:100%;">', unsafe_allow_html=True)
        if "messages" not in st.session_state:
            st.session_state.messages = [{"role": "assistant", "content": "👩‍⚖️ Hello! I’m LegalBot. Ask any legal question."}]
            
        for i, msg in enumerate(st.session_state.messages):
            key_prefix = f"msg_{i}"
            if msg["role"] == "user":
                st.markdown(f"<div style='text-align:right; margin:8px 0;'><b>You:</b> {msg['content']}</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div style='text-align:left; margin:8px 0;'><b>LegalBot:</b> {msg['content']}</div>", unsafe_allow_html=True)
                
                if i == len(st.session_state.messages) - 1 and i > 0:
                    if st.session_state.messages[i - 1]['role'] == 'user':
                        user_q = st.session_state.messages[i - 1]['content'] 
                        full_bot_a = msg['content']
                        references = st.session_state.get('last_references', [])
                        
                        add_quick_action_buttons(key_prefix)
                        add_feedback_buttons(username, user_q, full_bot_a, references, key_prefix)
                        
                        st.session_state.last_references = [] 

        st.markdown('</div>', unsafe_allow_html=True)

        # --- Display suggestion above the input field ---
        if st.session_state.get('suggested_prompt'):
            st.markdown(f"""
                <div style="padding: 10px; margin-bottom: 15px; border-radius: 8px; background: rgba(59, 130, 246, 0.15); color: #93c5fd; font-weight: 600;">
                    💡 Suggested Query: {st.session_state['suggested_prompt']}
                </div>
                """, unsafe_allow_html=True)
            
        placeholder_text = "Type your legal question here..."
        
        prompt = st.chat_input(placeholder_text)
        if prompt:
            st.session_state.last_references = []
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # --- MODIFIED LOGIC: Combine RAG with Uploaded Document Context ---
            doc_context = ""
            full_prompt = prompt
            
            if st.session_state.get('uploaded_file_data'):
                uploaded_text = st.session_state['uploaded_file_data']
                doc_context = (
                    "\n\n***ADDITIONAL REFERENCE DOCUMENT CONTENT***:\n"
                    f"{uploaded_text}\n"
                    "******************************\n"
                )
                full_prompt = (
                    f"Using the provided legal context AND the additional reference document, "
                    f"answer the following question: {prompt}"
                )
            # --- END MODIFIED LOGIC ---

            with st.spinner("Analyzing legal statutes and document..."):
                results = search_relevant_sections_semantic(prompt, db_data)
                
                # Pass the combined prompt (original question + doc context) to the LLM
                response = generate_llm_response(full_prompt + doc_context, results) 
                
                st.session_state.messages.append({"role": "assistant", "content": response})
                
                # Log interaction using the ORIGINAL prompt for clarity in logs
                db.log_interaction(username, prompt, response, [s for s, _ in results])
                st.rerun()

# ==============================================================
# ENTRY POINT
#==============================================================
if __name__ == "__main__":
    db_file_name = getattr(db, "DATABASE_FILE", "user_feedback.db")
    
    # Check if the database file exists based on the name defined in db_manager.py
    if not os.path.exists(db_file_name):
        conn = db.create_connection()
        if conn:
            db.create_tables(conn)
            conn.close()

    # FIX: Initialize session state variables *outside* the if/else block
    # This guarantees they exist on every run/refresh.
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if 'uploaded_file_data' not in st.session_state:
        st.session_state.uploaded_file_data = None
    if 'uploaded_file_name' not in st.session_state:
        st.session_state.uploaded_file_name = None
    if 'suggested_prompt' not in st.session_state:
        st.session_state.suggested_prompt = None
    if 'last_active_time' not in st.session_state:
        st.session_state.last_active_time = time.time()
    if 'username' not in st.session_state and st.session_state.authenticated:
        # Emergency check for missing username if authenticated is True (should rarely happen)
        st.session_state.authenticated = False
        st.session_state.clear()
        st.rerun()


    if not st.session_state.authenticated:
        show_auth_page()
    else:
        main_app_interface()