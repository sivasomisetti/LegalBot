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
import time
import io 
import tempfile 

# --- Import Database Manager (Required for logging) ---
import db_manager as db 

# Load environment variables (API Key)
load_dotenv()

# ==============================================================
# 1️⃣ CONFIGURATION AND INITIALIZATION
# ==============================================================

# Initialize Gemini client
try:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
except Exception as e:
    st.error(
        f"FATAL ERROR: Could not initialize Gemini client. "
        f"Ensure GEMINI_API_KEY is set. Details: {e}"
    )
    client = None

MODEL_NAME = "gemini-2.5-flash"
EMBEDDING_MODEL = "models/text-embedding-004"
NUM_RAG_RESULTS = 3
VECTOR_DB_FILE = "legal_vector_db.json"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2" 
USERNAME_GUEST = "unauthenticated_user" 
NAME_GUEST = "Guest"

# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if 'view_mode' not in st.session_state:
    st.session_state.view_mode = 'chat'


# ==============================================================
# 2️⃣ DUMMY AUTHENTICATION (For Logging/Display only)
# ==============================================================

class DummyAuthenticator:
    def logout(self, label, location):
        st.sidebar.button(label, key='dummy_logout_btn')

@st.cache_resource
def load_authenticator_config():
    """Returns a dummy authenticator object."""
    return DummyAuthenticator()

# --- DATABASE LOGGING AND FETCHING UTILITIES ---

def fetch_all_logs():
    """Retrieves all data from the feedback table for display."""
    conn = db.create_connection()
    if conn is None: return []
    
    cursor = conn.cursor()
    cursor.execute("SELECT timestamp, username, query, response_snippet, rating, retrieved_sections FROM feedback ORDER BY timestamp DESC")
    
    columns = [desc[0] for desc in cursor.description]
    data = cursor.fetchall()
    conn.close()
    
    return [dict(zip(columns, row)) for row in data]

def render_log_viewer(log_data):
    """Renders the main interaction log viewer page."""
    
    st.title("📝 Query Review & Feedback History")
    st.markdown("---")

    if not log_data:
        st.info("No queries have been logged yet.")
        return

    query_options = [f"{i+1}. {item['timestamp']} - {item['query'][:50]}..." for i, item in enumerate(log_data)]

    selected_query_index = st.selectbox(
        "Select a past query to review:",
        options=range(len(query_options)),
        format_func=lambda x: query_options[x]
    )

    selected_log = log_data[selected_query_index]

    st.markdown("---")
    st.markdown("### Full Interaction Details")

    st.info(f"**Query Time:** {selected_log['timestamp']}")
    st.warning(f"**User:** {selected_log['username']}")

    st.markdown("#### User Query")
    st.code(selected_log['query'], language='markdown')

    st.markdown("#### LegalBot Response")
    st.markdown(selected_log['response_snippet'])

    st.markdown("#### Retrieved Context (For Verification)")
    try:
        sections = json.loads(selected_log['retrieved_sections'])
        st.json(sections)
    except:
        st.code("Context sections could not be loaded/parsed.")

# --- RAG UTILITIES (Core AI Logic) ---

@st.cache_resource
def load_vector_db() -> List[Dict]:
    """Load local vector database created by create_embeddings.py."""
    if not os.path.exists(VECTOR_DB_FILE):
        st.error(f"Vector database '{VECTOR_DB_FILE}' not found. Please run the embedding creation script first.")
        return []

    try:
        with open(VECTOR_DB_FILE, "r", encoding="utf-8") as f:
            db_data = json.load(f)
            st.sidebar.success(f"✅ Loaded {len(db_data)} legal sections.")
            return db_data
    except Exception as e:
        st.error(f"Error loading vector database: {e}. Please ensure the JSON is valid.")
        return []

@st.cache_resource
def load_local_embedding_model():
    """Load the Sentence Transformer model for local query embedding."""
    try:
        from sentence_transformers import SentenceTransformer 
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return model
    except Exception as e:
        st.error(f"FATAL ERROR: Could not load local embedding model: {e}")
        return None

def get_embedding_local(text: str):
    """Generates embedding vector locally using Sentence Transformers."""
    model = load_local_embedding_model()
    if model is None: return None
    try:
        embedding = model.encode(text)
        return embedding 
    except Exception as e:
        st.warning(f"⚠️ Query embedding failed locally. Error: {e}")
        return None

def search_relevant_sections_semantic(user_query: str, db: List[Dict]) -> List[Tuple[str, str]]:
    """Semantic search using cosine similarity."""
    if not db: return []

    # Use the LOCAL embedding function
    query_embedding = get_embedding_local(user_query)
    if query_embedding is None: return []

    # Prepare data
    section_embeddings = [np.array(item["embedding"]) for item in db]
    query_vector = query_embedding.reshape(1, -1)
    db_vectors = np.array(section_embeddings)

    similarities = cosine_similarity(query_vector, db_vectors)[0]
    top_k_indices = np.argsort(similarities)[::-1][:NUM_RAG_RESULTS]
    
    results = [(db[i]["section_number"], db[i]["text"]) for i in top_k_indices]
    return results

def generate_llm_response(prompt: str, results: List[Tuple[str, str]]) -> str:
    """Generate synthesized answer using Gemini + RAG context."""
    if client is None: return "System Error: Gemini client not initialized."

    context = ""
    citation_list = []

    for section_number, text in results:
        context += f"**Section {section_number}:**\n{text}\n\n---\n\n"
        citation_list.append(f"Section {section_number}")

    prompt_template = f"""
You are a highly knowledgeable legal assistant specializing in Indian Criminal Law,
focusing on the Bharatiya Nyaya Sanhita (BNS), 2023.

---
**[CONTEXT PROVIDED FOR RAG]**
{context if context else 'No relevant local context retrieved.'}
---
[INSTRUCTIONS REMAIN THE SAME]
User query:
{prompt}
"""
    try:
        response = client.models.generate_content(model=MODEL_NAME, contents=prompt_template)
        full_response = response.text.strip()
        if citation_list:
            full_response += "\n\n**--- Local Citations (BNS, 2023) ---**\n"
            for citation in citation_list:
                full_response += f"• {citation}\n"
        return full_response
    except Exception as e:
        return f"⚠️ Unexpected error during generation: {e}"


# ==============================================================
# 6️⃣ STREAMLIT APP LOGIC (FINAL WORKING APP)
# ==============================================================

def main_app_interface():
    """Runs the core chatbot UI and logic (no login required)."""
    st.set_page_config(page_title="LegalBot: AI Reference System", layout="wide")
    st.title("⚖️ LegalBot: AI-Powered Reference System")
    st.sidebar.markdown(f"### Welcome, {NAME_GUEST}!")
    st.sidebar.info("System operational.")
    
    # --- NAVIGATION SETUP ---
    load_authenticator_config() # Loads dummy authenticator for stability
    
    if 'view_mode' not in st.session_state:
        st.session_state.view_mode = 'chat'
        
    st.sidebar.markdown("---")
    
    if st.sidebar.button("💬 Chat Interface"):
        st.session_state.view_mode = 'chat'
    
    if st.sidebar.button("📝 Review Query History"):
        st.session_state.view_mode = 'logs'

    # Show status of database loading
    db_data = load_vector_db()

    # --- HANDLE VIEW MODE ---
    if st.session_state.view_mode == 'logs':
        log_data = fetch_all_logs()
        render_log_viewer(log_data)
        return # Stop chat logic here

    # --- CHAT INTERFACE LOGIC (view_mode == 'chat') ---
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
        st.session_state.messages.append({"role": "assistant", "content": "Hello! I am LegalBot. Ask me about the Bharatiya Nyaya Sanhita, 2023."})
    
    # Display all messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # --- FILE UPLOADER (MOVED TO SIDEBAR) ---
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Upload Document")
    uploaded_file = st.sidebar.file_uploader(
        "Drag and drop file here",
        type=['pdf', 'docx', 'txt'],
        accept_multiple_files=False,
        key="file_uploader_sidebar",
        label_visibility="collapsed",
        help="Limit 200MB per file + PDF, DOCX, TXT formats."
    )

    # --- PROCESS UPLOADED FILE ---
    uploaded_text = ""
    if uploaded_file is not None:
        # Display file status right above the chat area
        uploaded_text = f"File Context: **{uploaded_file.name}** ready for query."
        st.info(uploaded_text)

    # ==========================================================
    # 🛑 BOTTOM-ALIGNED CHAT INPUT (The Final Professional Look) 🛑
    # ==========================================================
    
    # The st.chat_input is used for the modern chat bar look and send action
    # We use a placeholder that matches the simple, clean look requested
    prompt = st.chat_input("Type your Message...") 
    
    # --- PROCESS QUERY ---
    if prompt:
        
        # 1. Add user message
        user_message_content = prompt
        
        # Add file context to the message if a file was uploaded
        if uploaded_file is not None:
            user_message_content += f"\n\n[File Context: {uploaded_file.name}]"
            
        st.session_state.messages.append({"role": "user", "content": user_message_content})
        
        # Re-display user message
        with st.chat_message("user"):
            st.markdown(prompt)

        # 2. Process and display assistant response
        with st.chat_message("assistant"):
            if not db_data:
                st.error("Cannot process query: Vector database not loaded.")
                return

            with st.spinner("Analyzing legal statutes and synthesizing answer..."):
                # Combine file context with prompt for the RAG system
                full_prompt = prompt + (f"\n\n[DOCUMENT CONTEXT: {uploaded_text}]" if uploaded_file else "")
                
                retrieved_sections = search_relevant_sections_semantic(full_prompt, db_data)
                final_answer = generate_llm_response(full_prompt, retrieved_sections)
                
                # --- LOG TO DATABASE (FEEDBACK LOOP) ---
                section_summaries = [
                    {"section_number": s[0], "text_snippet": s[1][:50] + "..."} for s in retrieved_sections
                ]
                # Log interaction using the debug guest user
                db.log_interaction(USERNAME_GUEST, full_prompt, final_answer, section_summaries)
                st.sidebar.success("Query logged for review.")
                
                st.markdown(final_answer)

            st.session_state.messages.append({"role": "assistant", "content": final_answer})
            
# ==============================================================
# 7️⃣ APP ENTRY POINT (LAUNCH)
# ==============================================================

if __name__ == '__main__':
    # Initialize the database file first 
    import db_manager as db
    if not os.path.exists(db.DATABASE_FILE):
        conn = db.create_connection()
        if conn:
            db.create_tables(conn)
            conn.close()
            
    # Run the main Streamlit application logic directly
    main_app_interface()