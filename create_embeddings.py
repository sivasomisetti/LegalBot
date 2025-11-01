import os
import json
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from typing import List, Dict

# --- CONFIGURATION ---
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2" 
KNOWLEDGE_DIR = "extracted_data"
VECTOR_DB_FILE = "legal_vector_db.json" 


# ==============================================================
# 2️⃣ DATA LOADING
# ==============================================================

def load_legal_data() -> List[Dict]:
    """Load all extracted legal sections from JSON files in the knowledge directory."""
    legal_texts = []
    if not os.path.exists(KNOWLEDGE_DIR):
        print(f"❌ FATAL: Knowledge directory '{KNOWLEDGE_DIR}' not found. Cannot proceed.")
        return []

    json_files = [f for f in os.listdir(KNOWLEDGE_DIR) if f.endswith(".json")]
    for filename in json_files:
        filepath = os.path.join(KNOWLEDGE_DIR, filename)
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    legal_texts.extend(data)
        except Exception:
            continue
    return legal_texts


# ==============================================================
# 3️⃣ EMBEDDING CREATION (FIXED SECTION NUMBER EXTRACTION)
# ==============================================================

def create_embeddings():
    """Generate and save embeddings using a local Sentence Transformer model."""
    
    legal_data = load_legal_data()
    if not legal_data:
        return

    print(f"[INFO] Loading model '{EMBEDDING_MODEL_NAME}' from Hugging Face...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    texts = [item.get("text", "").strip() for item in legal_data if item.get("text")]
    
    print(f"[INFO] Creating embeddings for {len(texts)} legal sections...")
    embeddings = model.encode(texts, show_progress_bar=True)
    
    db = []
    text_index = 0
    for section in tqdm(legal_data, desc="Building vector DB"):
        if section.get("text"):
            # ✅ FIX: Extract the section number. We assume the key is 'section_number'
            # as it was used in the previous JSON structure. If your raw JSON uses a different key (e.g., 'id' or 'section'), 
            # you must change the first argument of .get() here.
            section_num = section.get("section_number") 
            
            db.append({
                "section_number": section_num if section_num else f"N/A-{text_index}", 
                "text": section["text"],
                "embedding": embeddings[text_index].tolist(),
                "source_file": section.get("source", "unknown")
            })
            text_index += 1

    # Save embeddings as a JSON file
    with open(VECTOR_DB_FILE, "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=4)
    print(f"\n✅ Saved {len(db)} sections → {VECTOR_DB_FILE}")

if __name__ == "__main__":
    if os.path.exists(VECTOR_DB_FILE):
        os.remove(VECTOR_DB_FILE)
    create_embeddings()