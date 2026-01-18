import pytest
import sqlite3
from unittest.mock import patch, MagicMock
from nlce.engine import NLetterTransformer

@pytest.fixture
def mock_db():
    conn = sqlite3.connect(":memory:")
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS words (
            word TEXT PRIMARY KEY,
            pos TEXT
        )
    ''')
    c.execute("INSERT INTO words (word, pos) VALUES (?, ?)", ("test", "NOUN"))
    c.execute("INSERT INTO words (word, pos) VALUES (?, ?)", ("four", "ADJ"))
    c.execute("INSERT INTO words (word, pos) VALUES (?, ?)", ("five", "NUM"))
    c.execute("INSERT INTO words (word, pos) VALUES (?, ?)", ("is", "VERB"))
    c.execute("INSERT INTO words (word, pos) VALUES (?, ?)", ("a", "DET"))
    conn.commit()
    return conn

@patch('nlce.engine.SentenceTransformer')
@patch('nlce.engine.spacy.load')
def get_mocked_engine(mock_spacy_load, mock_st, mock_db):
    # Mock spacy
    mock_nlp = MagicMock()
    mock_spacy_load.return_value = mock_nlp
    
    # Mock SentenceTransformer
    mock_st_model = MagicMock()
    mock_st.return_value = mock_st_model
    mock_st_model.encode.return_value = MagicMock()

    with patch('nlce.engine.NLetterTransformer._load_dictionary') as mock_load_dict:
        mock_load_dict.return_value = mock_db
        engine = NLetterTransformer()
    return engine
    

@patch('nlce.engine.ollama.generate')
def test_transform_success(mock_ollama_generate, mock_db):
    mock_ollama_generate.return_value = {'response': 'four'}
    engine = get_mocked_engine(mock_db=mock_db)

    text = "This is a test."
    n = 4
    result = engine.transform(text, n)
    
    # "This" is already 4 letters, so it should not be changed.
    # "is" should be changed to a 4-letter word.
    # "a" should be changed to a 4-letter word.
    # "test" is already 4 letters.
    # The mocked LLM will return 'four' for everything.
    assert result == "This four four test ."

@patch('nlce.engine.ollama.generate')
def test_compound_word_fallback(mock_ollama_generate, mock_db):
    # No direct candidates of length 6 exist in the mock_db
    mock_ollama_generate.return_value = {'response': 'four'}
    engine = get_mocked_engine(mock_db=mock_db)

    text = "testing" # 7 letters
    n = 6
    
    # Mocking generate_candidates to return empty list
    with patch.object(engine, '_generate_candidates', return_value=[]):
        result = engine.transform(text, n)

    # The compound word will be a combination of words from the db.
    # e.g. "isfour", "afour", "is-a" etc.
    # The result is not deterministic because of random.choice in _compound_word
    # So we just check the length
    assert len(result.split()[0]) == n

def test_pad_word_fallback(mock_db):
    engine = get_mocked_engine(mock_db=mock_db)

    text = "word"
    n = 8 # No candidates, and no way to compound to 8
    
    # Mocking generate_candidates and compound_word to return no results
    with patch.object(engine, '_generate_candidates', return_value=[]), \
         patch.object(engine, '_compound_word', return_value=None):
        result = engine.transform(text, n)

    assert len(result.split()[0]) == n

def test_word_with_correct_length_is_unchanged(mock_db):
    engine = get_mocked_engine(mock_db=mock_db)
    text = "test"
    n = 4
    result = engine.transform(text, n)
    assert result == "test"
