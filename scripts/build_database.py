import sqlite3
import json
from pathlib import Path
import spacy
from spacy.cli import download

def download_spacy_model(model="en_core_web_sm"):
    """
    Downloads a spacy model if it's not already installed.
    """
    try:
        spacy.load(model)
    except OSError:
        print(f"Downloading spacy model: {model}")
        download(model)

def build_database(json_path: str, db_path: str, spacy_model: str = "en_core_web_sm"):
    """
    Builds an SQLite database from a JSON dictionary, including POS information.
    """
    download_spacy_model(spacy_model)
    nlp = spacy.load(spacy_model)
    
    with open(json_path, "r") as f:
        words = json.load(f)
    
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    c.execute('''
        CREATE TABLE IF NOT EXISTS words (
            word TEXT PRIMARY KEY,
            pos TEXT
        )
    ''')
    
    for word in words.keys():
        doc = nlp(word)
        pos = doc[0].pos_ if doc else "UNKNOWN"
        c.execute("INSERT OR IGNORE INTO words (word, pos) VALUES (?, ?)", (word, pos))
        
    conn.commit()
    conn.close()
    
    print(f"Database created at {db_path}")

if __name__ == "__main__":
    json_path = Path(__file__).parent.parent / "nlce" / "data" / "dictionary.json"
    db_path = Path(__file__).parent.parent / "nlce" / "data" / "dictionary.db"
    build_database(str(json_path), str(db_path))
