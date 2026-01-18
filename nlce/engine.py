import spacy
from spacy.cli import download
import sqlite3
from pathlib import Path
from sentence_transformers import SentenceTransformer, util
import ollama
import random

class NLetterTransformer:

    PADDING_WORDS = {
        3: ["the", "and", "but"],
        4: ["that", "with", "this"],
        5: ["there", "which", "would"],
        6: ["should", "could", "always"],
        7: ["because", "however", "another"],
    }

    def __init__(self, db_path: str = "nlce/data/dictionary.db", spacy_model: str = "en_core_web_sm", st_model: str = "all-MiniLM-L6-v2", ollama_model: str = "gemma:2b"):
        self._download_spacy_model(spacy_model)
        self.nlp = spacy.load(spacy_model)
        self.db_connection = self._load_dictionary(db_path)
        self.st_model = SentenceTransformer(st_model)
        self.ollama_model = ollama_model

    def __del__(self):
        if self.db_connection:
            self.db_connection.close()

    def _download_spacy_model(self, model: str):
        try:
            spacy.load(model)
        except OSError:
            print(f"Downloading spacy model: {model}")
            download(model)

    def _load_dictionary(self, db_path: str) -> sqlite3.Connection:
        # Note: The database needs to be built first using the scripts/build_database.py script.
        if not Path(db_path).exists():
            raise FileNotFoundError(f"Database not found at {db_path}. Please run scripts/build_database.py to create it.")
        return sqlite3.connect(db_path)

    def _tokenize_and_analyze(self, text: str) -> list:
        doc = self.nlp(text)
        result = []
        for token in doc:
            result.append({
                "text": token.text,
                "pos": token.pos_,
                "is_punct": token.is_punct,
                "is_title": token.is_title,
                "is_upper": token.is_upper,
                "whitespace": token.whitespace_,
            })
        return result

    def _generate_candidates(self, n: int, pos: str = None) -> list:
        c = self.db_connection.cursor()
        if pos:
            c.execute("SELECT word FROM words WHERE LENGTH(word) = ? AND pos = ?", (n, pos))
        else:
            c.execute("SELECT word FROM words WHERE LENGTH(word) = ?", (n,))
        
        candidates = [row[0] for row in c.fetchall()]
        return candidates

    def _filter_candidates(self, original_word: str, candidates: list, top_n: int = 10) -> list:
        original_embedding = self.st_model.encode(original_word, convert_to_tensor=True)
        candidate_embeddings = self.st_model.encode(candidates, convert_to_tensor=True)
        
        cosine_scores = util.pytorch_cos_sim(original_embedding, candidate_embeddings)
        
        top_results = cosine_scores[0].topk(min(top_n, len(candidates)))
        
        return [candidates[i] for i in top_results.indices]

    def _get_context(self, text: str, target_word: str) -> str:
        return text.replace(target_word, "[TARGET]")

    def _rank_candidates(self, text: str, target_word: str, candidates: list, n: int) -> str:
        context = self._get_context(text, target_word)
        prompt = f"Given the context '{context}', choose the best {n}-letter replacement for [TARGET] from this list: {candidates}. Return only the chosen word."
        
        try:
            response = ollama.generate(model=self.ollama_model, prompt=prompt)
            return response['response'].strip()
        except ollama.ResponseError as e:
            print(f"Error communicating with Ollama: {e.error}")
            return candidates[0] if candidates else target_word

    def _post_process(self, original_token, new_word: str) -> str:
        if original_token["is_title"]:
            return new_word.title()
        if original_token["is_upper"]:
            return new_word.upper()
        return new_word.lower()

    def _compound_word(self, n: int) -> str:
        """
        Fallback strategy: Compounding.
        Tries to form a word of length n by concatenating two smaller words.
        """
        c = self.db_connection.cursor()
        for i in range(1, n):
            c.execute("SELECT word FROM words WHERE LENGTH(word) = ?", (i,))
            words1 = [row[0] for row in c.fetchall()]
            
            c.execute("SELECT word FROM words WHERE LENGTH(word) = ?", (n - i,))
            words2 = [row[0] for row in c.fetchall()]

            if words1 and words2:
                # For simplicity, pick a random combination.
                return random.choice(words1) + random.choice(words2)
        
        return None

    def _pad_word(self, n: int) -> str:
        """
        Fallback strategy: Padding.
        Uses a semantically neutral filler word of length n.
        """
        if n in self.PADDING_WORDS:
            return random.choice(self.PADDING_WORDS[n])
        
        # If no padding word of length n is available, generate a random string.
        return ''.join(random.choices('abcdefghijklmnopqrstuvwxyz', k=n))


    def transform(self, text: str, n: int) -> str:
        tokens = self._tokenize_and_analyze(text)
        
        new_sentence = ""
        original_sentence_words = [token['text'] for token in tokens if not token['is_punct']]
        
        for token in tokens:
            if token["is_punct"]:
                new_sentence += token["text"] + token["whitespace"]
                continue

            original_word = token["text"]
            if len(original_word) == n:
                new_sentence += original_word + token["whitespace"]
                continue
            
            # 1. Generate candidates with POS
            candidates = self._generate_candidates(n, token["pos"])
            
            # 2. Fallback: Generate candidates without POS
            if not candidates:
                candidates = self._generate_candidates(n)

            # 3. Filter and rank candidates
            if candidates:
                filtered_candidates = self._filter_candidates(original_word, candidates)
                if filtered_candidates:
                    best_word = self._rank_candidates(" ".join(original_sentence_words), original_word, filtered_candidates, n)
                    new_sentence += self._post_process(token, best_word) + token["whitespace"]
                    continue

            # 4. Fallback: Compounding
            compounded_word = self._compound_word(n)
            if compounded_word:
                new_sentence += self._post_process(token, compounded_word) + token["whitespace"]
                continue

            # 5. Fallback: Padding
            padded_word = self._pad_word(n)
            new_sentence += self._post_process(token, padded_word) + token["whitespace"]

        return new_sentence

if __name__ == '__main__':
    # This will fail if the database is not built first.
    # Run `python3 scripts/build_database.py` to build it.
    try:
        engine = NLetterTransformer()
        text = "This is a simple test sentence."
        n = 4
        new_sentence = engine.transform(text, n)
        print(f"Original: {text}")
        print(f"NLCE (n={n}): {new_sentence}")
        
        text = "The quick brown fox jumps over the lazy dog."
        n = 5
        new_sentence = engine.transform(text, n)
        print(f"\nOriginal: {text}")
        print(f"NLCE (n={n}): {new_sentence}")
    except FileNotFoundError as e:
        print(e)
