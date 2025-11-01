import bcrypt
import db_manager as db
import os
import sys

# --- Configuration for the FIRST User ---
USERNAME = "testuser"
NAME = "Admin User"
PASSWORD = "password123" # Use a strong temporary password

# Check if DB file exists
if not os.path.exists(db.DATABASE_FILE):
    print(f"FATAL: Database file '{db.DATABASE_FILE}' not found. Run 'python db_manager.py' first.")
    sys.exit(1)

# Hash the password
print(f"[INFO] Hashing password for {USERNAME}...")
try:
    hashed_password = bcrypt.hashpw(PASSWORD.encode(), bcrypt.gensalt()).decode()
except Exception as e:
    print(f"[ERROR] Could not hash password. Ensure 'bcrypt' is installed. Details: {e}")
    sys.exit(1)

# Insert user into SQLite database
print(f"[INFO] Attempting to insert user '{USERNAME}'...")
if db.get_user(USERNAME):
    print(f"✅ User '{USERNAME}' already exists in DB. Proceeding to launch.")
else:
    if db.add_user(USERNAME, NAME, hashed_password):
        print(f"✅ SUCCESS: User '{USERNAME}' inserted successfully!")
    else:
        print(f"❌ FAILURE: Could not insert user.")

print("\n--- NEXT STEP: Relaunch the Streamlit App. ---")