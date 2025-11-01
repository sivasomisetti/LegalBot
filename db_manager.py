import sqlite3
import datetime
import json
from typing import List, Dict, Optional

DATABASE_FILE = "user_feedback.db"

# --- 1. Initialization ---

def create_connection():
    """Create a database connection to the SQLite database."""
    conn = None
    try:
        conn = sqlite3.connect(DATABASE_FILE)
        return conn
    except sqlite3.Error as e:
        print(f"Database connection error: {e}")
        return None

def create_tables(conn: sqlite3.Connection):
    """Create necessary tables for users and feedback/queries."""
    cursor = conn.cursor()
    
    # Users table for Sign In/Sign Up
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            password_hash TEXT NOT NULL
        );
    """)
    
    # Feedback table for storing query history and ratings
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            timestamp DATETIME,
            query TEXT NOT NULL,
            response_snippet TEXT,
            retrieved_sections TEXT,
            rating INTEGER,
            FOREIGN KEY(username) REFERENCES users(username)
        );
    """)
    conn.commit()

# --- 2. User Management ---

def add_user(username: str, name: str, password_hash: str) -> bool:
    """Adds a new user to the database."""
    conn = create_connection()
    if conn is None:
        return False
    try:
        cursor = conn.cursor()
        cursor.execute("INSERT INTO users VALUES (?, ?, ?)", (username, name, password_hash))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        # Username already exists
        return False
    except sqlite3.Error as e:
        print(f"Error adding user: {e}")
        return False
    finally:
        if conn:
            conn.close()

def get_user(username: str) -> Optional[Dict]:
    """Retrieves a user's details."""
    conn = create_connection()
    if conn is None:
        return None
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT username, name, password_hash FROM users WHERE username=?", (username,))
        row = cursor.fetchone()
        if row:
            return {"username": row[0], "name": row[1], "password_hash": row[2]}
        return None
    except sqlite3.Error as e:
        print(f"Error retrieving user: {e}")
        return None
    finally:
        if conn:
            conn.close()
            
# --- 3. Feedback/Query Logging ---

def log_interaction(username: str, query: str, response: str, retrieved_sections: List[Dict], rating: Optional[int] = None):
    """Logs a user interaction and its details into the database."""
    conn = create_connection()
    if conn is None:
        return
    try:
        cursor = conn.cursor()
        
        # Convert list of dicts to JSON string for storage
        retrieved_json = json.dumps(retrieved_sections)
        
        cursor.execute("""
            INSERT INTO feedback (username, timestamp, query, response_snippet, retrieved_sections, rating)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            username,
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            query,
            response[:500], # Store snippet of response
            retrieved_json,
            rating
        ))
        conn.commit()
    except sqlite3.Error as e:
        print(f"Error logging interaction: {e}")
    finally:
        if conn:
            conn.close()

# --- Initial Database Setup ---
if __name__ == '__main__':
    conn = create_connection()
    if conn:
        create_tables(conn)
        print(f"Database '{DATABASE_FILE}' initialized and tables created.")
        conn.close()