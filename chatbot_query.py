import os
import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# --- CONFIGURATION ---
INDEX_FILE_PATH = "data/indexed_legal_data.json"
EMBEDDINGS_FILE_PATH = "data/legal_text_embeddings.npy"
MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2' # Must match the model used for embedding
TOP_K = 3 # Number of legal sections to retrieve for context

# --- LLM PLACEHOLDER ---
# NOTE: In a real-world application, you would replace this function 
# with an API call to a large language model like Gemini, OpenAI, etc.
def generate_llm_response(prompt, context):
    """
    Simulates sending the context and prompt to an LLM to generate a sophisticated answer.
    """
    if not context:
        return "I apologize, but I could not find relevant information in the legal acts."
    
    # Simple, non-API-based response using the context
    response = (
        "Based on the provisions of the law you provided (The Bharatiya Nyaya Sanhita, 2023):\n\n"
        "--- RETRIEVED LEGAL CONTEXT ---\n"
    )
    
    for i, section in enumerate(context):
        # The section['raw_text'] contains the full, clean text of the section
        # We limit it here for display purposes.
        source_text = section['raw_text']
        display_text = source_text if len(source_text) < 500 else source_text[:500] + "..."
        
        response += f"\n**Source {i+1}** (Section ID: {section['id']}, Document: {section['document_name']}):\n"
        response += f"*{display_text}*\n"
        response += f"---"

    response += f"\n\n**To answer your query ('{prompt}'):** A real LLM would synthesize the information above to provide a clear, concise answer about the respective act and its provisions, including specific sections or punishments."
    return response


def mean_pooling(model_output, attention_mask):
    """Function to perform mean pooling for Sentence-Transformers models."""
    token_embeddings = model_output[0] 
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return sum_embeddings / sum_mask

def find_relevant_sections(query, index_data, embeddings):
    """
    Performs semantic search to find the most relevant legal sections.
    """
    print("\n[INFO] Initializing model and performing search...")
    
    # Load Model
    try:
        # Load the model and tokenizer only once if possible, but safe to load here too.
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModel.from_pretrained(MODEL_NAME)
    except Exception as e:
        print(f"ERROR: Could not load transformer model '{MODEL_NAME}'. Details: {e}")
        return None

    # 1. Embed the Query
    encoded_input = tokenizer(query, padding=True, truncation=True, return_tensors='pt')
    with torch.no_grad():
        model_output = model(**encoded_input)
        query_embedding = mean_pooling(model_output, encoded_input['attention_mask']).cpu().numpy()

    # 2. Calculate Similarity (Cosine Similarity)
    query_embedding = query_embedding.reshape(1, -1) 
    similarity_scores = cosine_similarity(query_embedding, embeddings)[0]

    # 3. Get Top K Results
    top_k_indices = np.argsort(similarity_scores)[::-1][:TOP_K]

    # 4. Retrieve Context
    retrieved_context = [index_data[i] for i in top_k_indices]
    
    return retrieved_context

def main():
    try:
        # Load static data once
        with open(INDEX_FILE_PATH, 'r', encoding='utf-8') as f:
            index_data = json.load(f)
        embeddings = np.load(EMBEDDINGS_FILE_PATH)
    except Exception as e:
        print("FATAL ERROR: Could not load required data files.")
        print(f"Ensure 'data/indexed_legal_data.json' and 'data/legal_text_embeddings.npy' exist. Details: {e}")
        return
    
    print("--- Legal Chatbot Initialized ---")
    print(f"Knowledge Base: {len(index_data)} sections of the Bharatiya Nyaya Sanhita, 2023.")
    print("Type 'exit' to quit.")

    while True:
        user_query = input("\n[User Query] -> ")
        if user_query.lower() == 'exit':
            break

        if not user_query.strip():
            continue

        # Find the most relevant legal sections
        context = find_relevant_sections(user_query, index_data, embeddings)
        
        if context:
            # Generate the final response using the retrieved context
            final_answer = generate_llm_response(user_query, context)
            print("\n" + "="*80)
            print("[Chatbot Answer]")
            print(final_answer)
            print("="*80)
        else:
            print("[Chatbot Answer] Error in retrieval.")

if __name__ == "__main__":
    main()