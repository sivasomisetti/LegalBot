# app.py
# Final: Version R UI - NATIVE STREAMLIT SIDEBAR RE-IMPLEMENTED WITH ALL REQUESTED ELEMENTS AND CSS ALIGNMENTS

import streamlit as st
import os
import json
import numpy as np
import time
import random
import base64
import pandas as pd
import streamlit.components.v1 as components
from typing import List, Dict, Tuple
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# IMPORTANT: your DB manager import - keep as you had it
import db_manager as db

# LLM client import (keep as you had it)
try:
    from google import genai
except Exception:
    genai = None

# ==============================================================
# CONFIG
# ==============================================================
load_dotenv()
# Set initial_sidebar_state to 'expanded' to ensure it's open by default
st.set_page_config(page_title="⚖️ LegalBot", layout="wide", initial_sidebar_state="expanded") # IMPORTANT: Set to expanded

MODEL_NAME = "gemini-2.5-flash-lite"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
VECTOR_DB_FILE = "legal_vector_db.json"
NUM_RAG_RESULTS = 3

# Try to initialize Gemini client (fail silently if missing)
try:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
except Exception:
    client = None

# ==============================================================
# File path to your robot image (confirmed by you)
# ==============================================================
ROBOT_LOCAL_PATH = "/Users/ajay/Desktop/chatbot/assets/robo.png"

# Fallback: Encode image as base64 for reliable display in components.html
def image_to_data_uri(path: str) -> str:
    """Converts a local image file to a Base64 data URI."""
    if not os.path.exists(path):
        return ""
    mime = "image/png"
    if path.lower().endswith((".jpg", ".jpeg")):
        mime = "image/jpeg"
    with open(path, "rb") as f:
        enc = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{enc}"

# ==============================================================
# GLOBAL CSS (Crucial for Layout and Styling) - Z-INDEX FIX APPLIED
# ==============================================================
st.markdown(
    """
<style>
/* Page gradient - FINAL CORRECTED DARK SCHEME */
[data-testid="stAppViewContainer"] {
  background: linear-gradient(180deg,#000000 0%, #041428 45%, #000000 100%) !important;
  color: #EAF8FF !important;
}

/* Custom fixed background for animations */
[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    background: transparent; /* Gradient is on the main container now */
    z-index: -2; 
}

/* Hide Streamlit header (top bar) and toolbar - TEMPORARILY DISABLED for stability*/
/* [data-testid="stHeader"] { visibility: hidden; height: 0; } */
/* [data-testid="stToolbar"] { visibility: hidden; } */


/* Make the actual sidebar look darker and blend better */
[data-testid="stSidebar"] {
    background-color: #041428 !important; /* Darker background for the sidebar */
    padding-top: 20px; /* Add some padding at the top */
    min-width: 250px !important; 
}

/* Style for buttons within the sidebar */
[data-testid="stSidebar"] .stButton>button {
    text-align: left;
    background: rgba(255,255,255,0.03) !important;
    border: none !important;
    width: 100%;
    padding: 10px 15px !important;
    margin-bottom: 5px;
    color: #EAF8FF !important; /* Ensure text color is visible */
    font-weight: 600 !important;
}
/* RESTORED: BUTTON HOVER EFFECT */
[data-testid="stSidebar"] .stButton>button:hover {
    background: rgba(255,255,255,0.05) !important;
    box-shadow: 0 0 10px rgba(59, 130, 246, 0.3) !important; 
    transform: none !important;
}

/* Style for primary button in sidebar */
[data-testid="stSidebar"] .stButton[data-testid="st-cc-New Query"] > button {
    background-color: #3b82f6 !important; /* Primary color for "New Query" */
    color: white !important;
}
[data-testid="stSidebar"] .stButton[data-testid="st-cc-New Query"] > button:hover {
    background-color: #2563eb !important;
}


/* General Content Styles */
.nav-link { color: rgba(230,250,255,0.9); text-decoration:none; font-weight:700; padding:6px 10px; border-radius:8px; cursor:pointer; }
.hero-left { color:#F7FEFF; }
.h-title { font-size:56px; font-weight:800; margin:0; line-height:1.02; letter-spacing:-0.6px; }


/* Custom Nav Button Styles (Public View) */
div[data-testid="stHorizontalBlock"] > div > div > button {
    background: rgba(255,255,255,0.03) !important;
    color: #EAF8FF !important;
    padding:8px 12px !important;
    border-radius:10px !important;
    border:1px solid rgba(255,255,255,0.04) !important;
    font-weight:700 !important;
    transition: all 0.2s ease-in-out;
}
div[data-testid="stHorizontalBlock"] > div > div > button:hover { 
    transform: translateY(-2px); 
    box-shadow: 0 0 15px rgba(59, 130, 246, 0.5) !important; 
}


/* Chat input specific styling */
div.stChatInputContainer {
    /* Set padding to push content up from the fixed chat bar */
    padding-top: 50px; 
}
/* Ensure expander header looks clean inside sidebar */
[data-testid="stSidebar"] [data-testid="stExpander"] div[role="button"] {
    background: transparent !important;
    border: none !important;
    margin-bottom: 5px;
    padding: 0 5px 0 0;
    color: #EAF8FF; /* Text color for expander header */
}
[data-testid="stSidebar"] [data-testid="stExpander"] div[role="button"] p {
    font-weight: 700;
    color: #93c5fd; /* Title for expander */
}

/* Styling for the Welcome message inside the sidebar (to separate it) */
.sidebar-welcome {
    font-size: 24px;
    font-weight: 700;
    margin-bottom: 20px;
    color: #F7FEFF;
    padding: 0 5px;
}

/* FIX: Ensure the main title is left-aligned and on one line */
.main-content-title {
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 20px;
    text-align: left;
    white-space: nowrap; /* Keep on one line */
}

/* --- START STAR BACKGROUND ANIMATION CSS --- */
/* Base styles for particles container */
.particles-container {
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: -100 !important; /* AGGRESSIVE Z-INDEX FIX */
    overflow: hidden; 
}

/* Styles for individual particles (stars) */
.particle {
    position: absolute;
    width: 2px;
    height: 2px;
    background: rgba(255, 255, 255, 0.6);
    border-radius: 50%;
    opacity: 0;
    animation: moveParticle linear infinite;
    box-shadow: 0 0 4px rgba(255, 255, 255, 0.7);
}

/* Keyframes definition for particle movement */
@keyframes moveParticle {
    0% {
        opacity: 0;
        transform: translate(0, 0);
    }
    10% {
        opacity: 0.7;
    }
    90% {
        opacity: 0.7;
    }
    100% {
        opacity: 0;
        transform: translate(var(--x-end), var(--y-end)); /* Uses CSS variables defined in Python */
    }
}

/* Simple bubble effects (Optional, from previous code) */
.bg-bubble {
    position: absolute;
    background: rgba(59, 130, 246, 0.1);
    border-radius: 50%;
    opacity: 0.2;
    animation: pulse 15s ease-in-out infinite alternate;
    filter: blur(20px);
    z-index: -100 !important; /* AGGRESSIVE Z-INDEX FIX */
}
.b1 { width: 300px; height: 300px; top: 10%; left: 5%; }
.b2 { width: 450px; height: 450px; top: 60%; left: 80%; }
.b3 { width: 200px; height: 200px; top: 70%; left: 15%; }

@keyframes pulse {
    from { transform: scale(0.9); opacity: 0.15; }
    to { transform: scale(1.1); opacity: 0.25; }
}
/* --- END STAR BACKGROUND ANIMATION CSS --- */

</style>
""",
    unsafe_allow_html=True,
)

# ==============================================================
# DATABASE + EMBEDDINGS UTILITIES (unchanged behaviour)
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
def handle_quick_action(action_type: str):
    if action_type == "view_refs":
        refs = st.session_state.get("last_references", [])
        ref_list = ", ".join(f"Section {r}" for r in refs) if refs else "None."
        st.session_state.messages.append({"role": "assistant", "content": f"**📚 Cited Sections:** {ref_list}"})
    elif action_type == "follow_up":
        st.session_state.messages.append({"role": "assistant", "content": "What follow-up question do you have?"})
    elif action_type == "new_query":
        st.session_state.messages = [{"role": "assistant", "content": "👩‍⚖️ New conversation started. Ask me anything about the Bharatiya Nyaya Sanhita."}]
    
    st.session_state.last_references = []
    st.session_state.view_mode = "chat"
    st.rerun() 


def add_quick_action_buttons(key_prefix: str):
    st.markdown('<div style="width:95%; margin-left:1.5rem;">', unsafe_allow_html=True)
    refs = st.session_state.get("last_references", [])
    if refs:
        # Use simple st.button instead of columns for better styling control
        col1, col2 = st.columns([0.2, 0.8])
        with col1:
            # UNIQUE KEY FIX
            if st.button("View Cited Sections", key=f"{key_prefix}_view_refs"):
                handle_quick_action("view_refs")
        with col2:
            # UNIQUE KEY FIX
            if st.button("Ask a Follow-up", key=f"{key_prefix}_follow_up"):
                handle_quick_action("follow_up")
    st.markdown('</div>', unsafe_allow_html=True)


def add_feedback_buttons(username: str, user_q: str, bot_a: str, results: List, key_prefix: str):
    st.markdown('<div style="width: 90%; float: left; clear: both; margin-left: 1.5rem; padding-bottom: 1rem;">', unsafe_allow_html=True)
    fcols = st.columns([0.08, 0.08, 0.84])
    with fcols[0]:
        # UNIQUE KEY FIX
        if st.button("👍", key=f"{key_prefix}_like"):
            db.log_interaction(username, user_q, bot_a, results, rating=1)
            st.toast("Thanks — feedback logged!", icon="✅")
    with fcols[1]:
        # UNIQUE KEY FIX
        if st.button("👎", key=f"{key_prefix}_dislike"):
            db.log_interaction(username, user_q, bot_a, results, rating=0)
            st.toast("Feedback logged — we'll review.", icon="❌")
    st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================
# Authentication Form Rendering Function
# ==============================================================
def render_auth_form(default_mode: str):
    st.title("⚖️ LegalBot Authentication")
    
    # Determine the default index based on the triggered mode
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
                    st.query_params['section'] = 'auth_login' # Switch to login view after successful registration
                    st.rerun()
                else:
                    st.error("Registration failed. Check database logs.")
            else:
                if db.verify_user(username, password):
                    st.session_state.authenticated = True
                    st.session_state.username = username
                    st.session_state.name = db.get_user(username)["name"]
                    
                    # --- CRITICAL FIX: Clear the auth section parameter after successful login ---
                    if 'section' in st.query_params: 
                        st.query_params.pop('section')
                        
                    st.rerun() # Takes user to main_app_interface
                else:
                    st.error("Invalid username or password.")
    
    with col_auth_btns[1]:
        # Closes the auth view and returns to the home screen
        if st.button("Close", key="auth_close"):
            st.query_params.pop('section', None) # Clear section parameter
            st.rerun()


# ==============================================================
# MAIN PAGE RENDERING (Home/Features/Solutions - Public View)
# ==============================================================
def show_auth_page():
    
    # --- TOP NAVIGATION BAR (Stable Native Buttons) ---
    # Col structure for alignment (4 functional nav links + 2 auth buttons)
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

    # Login/Signup buttons are now handled with native buttons for stability
    with nav_col5:
        # Use nested columns to position login/signup links right
        col_auth_links = st.columns([0.5, 0.5])
        with col_auth_links[0]:
            if st.button("Log In", key="nav_login"):
                st.query_params['section'] = 'auth_login'
                st.rerun()
        with col_auth_links[1]:
            if st.button("Sign Up", key="nav_signup"):
                st.query_params['section'] = 'auth_register'
                st.rerun()

    st.markdown("---") # Visual separator

    # --- CONTENT RENDERING LOGIC ---
    query_params = st.query_params
    current_section = query_params.get('section', 'home')

    # Handle Auth request by rendering the specific form function
    if current_section.startswith('auth_'):
        mode = current_section.split('_')[1] # 'login' or 'register'
        st.markdown('<div class="section-container">', unsafe_allow_html=True)
        render_auth_form(mode)
        st.markdown('</div>', unsafe_allow_html=True)
        return # *** CRITICAL: MUST return to prevent home/chat logic from running ***

    # Handle Feature/Home Rendering
    if current_section == "home":
        # --- HOME SCREEN / HERO SECTION ---
        
        # RESTORED BACKGROUND ANIMATION
        # Generate background particles/bubbles (needs to be done on every rerun)
        bubble_html = '<div class="bg-bubble b1"></div><div class="bg-bubble b2"></div><div class="bg-bubble b3"></div>'
        particles_html = []
        num_particles = 150 # ENHANCED: More particles
        for i in range(num_particles):
            start_x = random.randint(0, 100)
            start_y = random.randint(0, 100)
            end_x = random.randint(-80, 80) # ENHANCED: Wider movement range
            end_y = random.randint(-80, 80) # ENHANCED: Wider movement range
            duration = random.uniform(15, 30) # ENHANCED: Slightly faster animation
            delay = random.uniform(0, 25) # ENHANCED: Adjusted delay
            particle_style = (
                f"top: {start_y}%; left: {start_x}%; "
                f"animation-duration: {duration:.2f}s; "
                f"animation-delay: {delay:.2f}s; "
                f"--x-end: {end_x}px; --y-end: {end_y}px;"
            )
            particles_html.append(f'<div class="particle" style="{particle_style}"></div>')
        particles_container = '<div class="particles-container">' + "".join(particles_html) + '</div>'
        
        # *** THIS IS WHERE THE ANIMATION HTML IS INSERTED ***
        # Inserting the particle HTML early in the page structure
        st.markdown(bubble_html + particles_container, unsafe_allow_html=True)
        # END RESTORED BACKGROUND ANIMATION

        left_col, right_col = st.columns([1.0, 0.9], gap="large")

        with left_col:
            st.markdown('<div class="hero-left">', unsafe_allow_html=True)
            st.markdown('<div class="h-title">AI-Powered<br/>Legal Assistant</div>', unsafe_allow_html=True)
            st.markdown('<div class="h-desc">Ask questions, get legal information, and understand documents — all in seconds.</div>', unsafe_allow_html=True)
            st.markdown('<div class="features">', unsafe_allow_html=True)
            st.markdown('<div class="feature-item">✔ Ask any legal question in simple language</div>', unsafe_allow_html=True)
            st.markdown('<div class="feature-item">✔ Quickly get summaries of legal documents</div>', unsafe_allow_html=True)
            st.markdown('<div class="feature-item">✔ Instantly gain insights powered by AI</div>', unsafe_allow_html=True)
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

            # Robot HTML with floatY animation (RESTORED)
            robot_html = f"""
            <div style="width:420px;height:520px;border-radius:18px;overflow:hidden;
                background: linear-gradient(180deg, rgba(255,255,255,0.015), rgba(255,255,255,0.01));
                box-shadow: 0 16px 48px rgba(2,6,30,0.6);
                display:flex;align-items:center;justify-content:center;padding:12px;
                transform: translateY(-60px);">
                
                {"<div style='color:#dbeeff;text-align:center;padding:20px;'>Robot image not found<br>Place robo.png in assets folder</div>" if not img_url else f'<img src="{img_url}" style="max-width:92%; max-height:92%; object-fit:contain; display:block; transform-origin:center bottom; filter: drop-shadow(0 20px 40px rgba(6,20,60,0.45)); animation: floatY 4.8s ease-in-out infinite;" alt="LegalBot robot"/>'}
            </div>
            <style>
            @keyframes floatY {{ 0% {{ transform: translateY(0px) scale(1) }} 50% {{ transform: translateY(-16px) scale(1.005) }} 100% {{ transform: translateY(0px) scale(1) }} }}
            </style>
            """
            components.html(robot_html, height=560, scrolling=False)
            
        st.markdown('</div>', unsafe_allow_html=True) # Close hero div
        
    else:
        # --- FEATURE/SOLUTION/USECASE SCREEN ---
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
            <div class="section-item">
                <h4>Scenario: Academic Research</h4>
                <p>A student asks, "Compare the definition of 'thief' in the old IPC versus the new Bharatiya Nyaya Sanhita." LegalBot generates a comparative table or summary based on both legislative texts.</p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(f'<p style="text-align:center;"><a href="?" style="color:#3b82f6; font-weight:700; text-decoration:none;">← Back to Home</a></p>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)
        # Final cleanup of URL parameter
        if 'section' in st.query_params:
             st.query_params.pop('section')


# ==============================================================
# MAIN APP INTERFACE (chat + profile panel) 
# ==============================================================
def main_app_interface():
    username = st.session_state.get("username", "Unknown")
    name = st.session_state.get("name", username)
    user_data = db.get_user(username)
    
    # 1. SIDEBAR CONTENT (Using native st.sidebar)
    with st.sidebar:
        # A. WELCOME MESSAGE (Top of Sidebar)
        st.header(f"👋 Welcome, {name}") 
        
        # B. USER DETAILS (Collapsible Section)
        with st.expander("👤 User Details", expanded=False):
            # Using native st.write for robustness
            st.write(f'**Name:** {user_data.get("name", "N/A")}')
            st.write(f'**Email:** {username}')
            last_active = user_data.get("last_active", "N/A") 
            st.write(f'**Last Active:** {last_active}')
            
        
        # C. AI WORKFLOW CONTROLS 
        st.subheader("💬 AI Legal Workflow") 
        
        # Ensure buttons trigger state change and rerun
        if st.button("⚖️ Current Chat", key="current_chat_mode_sidebar", use_container_width=True):
            st.session_state.view_mode = "chat"
            st.rerun() 
            
        if st.button("⏱️ Review History", key="review_history_mode_sidebar", use_container_width=True):
            st.session_state.view_mode = "logs"
            st.rerun() 
            
        if st.button("➕ New Query", key="new_query_mode_sidebar", type="primary", use_container_width=True):
            handle_quick_action("new_query")

        # Document Upload Area
        st.markdown("---")
        st.subheader("🗂️ Document Vault") 
        st.file_uploader("Upload File for Analysis", type=['pdf','docx','txt'], help="Limit 200MB per file")
        
        # Logout button at the bottom of the sidebar
        st.markdown("---")
        if st.button("🚪 Logout", key="logout_sidebar_bottom", use_container_width=True):
            st.session_state.authenticated = False
            st.session_state.clear()
            st.rerun()


    # 2. MAIN CONTENT AREA (Title, Chat, Input)
    
    # Header Row: Title Center
    title_col1, title_col2, title_col3 = st.columns([0.15, 0.70, 0.15])
    
    with title_col2:
        st.markdown('<div style="text-align: center; margin-top: 5px;">', unsafe_allow_html=True)
        st.title("⚖️ LegalBot: AI-Powered Reference System")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---") # Visual separator
    
    # Initialize state variables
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
                # Retrieve and format history
                df = pd.read_sql("SELECT timestamp, user_query, bot_response, rating FROM feedback WHERE username = ? ORDER BY timestamp DESC", conn,
                                 params=(username,))
                
                if df.empty:
                    st.info("You haven't logged any interactions yet.")
                else:
                    df['Timestamp'] = pd.to_datetime(df['timestamp']).dt.strftime('%Y-%m-%d %H:%M')
                    df['Rating'] = df['rating'].apply(lambda x: '👍' if x == 1 else ('👎' if x == 0 else 'N/A'))
                    df.rename(columns={'user_query': 'Question', 'bot_response': 'Bot Answer'}, inplace=True)
                    st.dataframe(df[['Timestamp', 'Question', 'Bot Answer', 'Rating']], use_container_width=True)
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
                
                # *** DUPLICATE KEY FIX: Only show buttons for the last message AND if it's not the first-ever message (i > 0) ***
                if i == len(st.session_state.messages) - 1 and i > 0:
                    # Check if the preceding message was a user query (standard flow)
                    if st.session_state.messages[i - 1]['role'] == 'user':
                        user_q = st.session_state.messages[i - 1]['content'] 
                        full_bot_a = msg['content']
                        references = st.session_state.get('last_references', [])
                        
                        add_quick_action_buttons(key_prefix)
                        add_feedback_buttons(username, user_q, full_bot_a, references, key_prefix)
                        
                        # Clear references state after they are used
                        st.session_state.last_references = [] 

        st.markdown('</div>', unsafe_allow_html=True)

        # Note: The CSS at the top manages the vertical spacing for the chat input.
        prompt = st.chat_input("Type your legal question here...")
        if prompt:
            # Re-initialize references state
            st.session_state.last_references = []
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.spinner("Analyzing legal statutes..."):
                results = search_relevant_sections_semantic(prompt, db_data)
                response = generate_llm_response(prompt, results)
                st.session_state.messages.append({"role": "assistant", "content": response})
                
                # Log interaction with the references list
                db.log_interaction(username, prompt, response, [s for s, _ in results])
                st.rerun()

# ==============================================================
# ENTRY POINT
# ==============================================================
if __name__ == "__main__":
    # Ensure DB exists
    if not os.path.exists(getattr(db, "DATABASE_FILE", "chatbot_feedback.db")):
        conn = db.create_connection()
        if conn:
            db.create_tables(conn)
            conn.close()

    # Determine authentication status
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
        
    # Initialize view mode if missing
    if "view_mode" not in st.session_state:
        st.session_state.view_mode = "chat"

    if not st.session_state.authenticated:
        # User is NOT authenticated -> show Public/Auth page ONLY.
        show_auth_page()
    else:
        # User IS authenticated -> show Main App interface with sidebar.
        main_app_interface()