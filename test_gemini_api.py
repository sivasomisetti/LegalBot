import os
from google import genai
from dotenv import load_dotenv

# Load your .env file (optional if you stored key there)
load_dotenv()

# Read key (either from .env or paste directly)
API_KEY = os.getenv("GEMINI_API_KEY") or "your_actual_api_key_here"

try:
    client = genai.Client(api_key=API_KEY)
    print("✅ Gemini client initialized successfully!")

    # Send a simple test prompt
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents="Hello! Can you tell me what 2 + 2 is?"
    )

    print("\nResponse from Gemini:")
    print(response.text)

except Exception as e:
    print(f"❌ Error: {e}")
