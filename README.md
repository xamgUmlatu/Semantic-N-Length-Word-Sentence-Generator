This document is designed as a standalone **Technical Specification & Implementation Plan**. You can copy and paste this directly into a project wiki, a README, or provide it as a system prompt for an LLM/Codex to begin development.

---

# Technical Specification: N-Letter Constraint Engine (NLCE)

## 1. Overview

The **N-Letter Constraint Engine (NLCE)** is a language-agnostic, local-first library designed to transform any input string into a version where every word is exactly  letters long. It uses a hybrid approach of **deterministic dictionary filtering** and **semantic LLM ranking** to maintain meaning without relying on expensive cloud APIs.

The engine is built as a **black-boxed utility**: it accepts a string and a target integer, and returns a modified string, hiding the complexity of vector math and LLM inference from the end user.

---

## 2. System Architecture

To run efficiently on local hardware (8GB+ RAM), the NLCE uses a 4-stage "Funnel" pipeline:

### **Stage 1: The Tokenizer (Input Processing)**

* **Action:** Breaks the input string into a structured list of objects.
* **Data Structure:** `[{ "word": "Hello", "pos": "noun", "is_n": false, "clean": "hello" }]`.
* **Logic:** Identifies punctuation and casing to ensure they can be restored in the final output.

### **Stage 2: The Candidate Generator (Deterministic Search)**

* **Action:** Queries a local SQLite/JSON dictionary for all words of length .
* **Constraint:** This stage is strictly mechanical. If , only words with 5 letters are pulled.
* **Efficiency:** Uses indexed lookups to return results in milliseconds.

### **Stage 3: The Semantic Filter (Vector Similarity)**

* **Tool:** A tiny, local embedding model (e.g., `all-MiniLM-L6-v2`).
* **Action:** 1.  Calculates the "cosine similarity" between the original word and the thousands of -letter candidates.
2.  Narrows the list down to the **Top 5-10** most semantically related candidates.
* **Benefit:** Reduces the "cognitive load" on the LLM in the next stage.

### **Stage 4: The LLM Ranker (Contextual Judge)**

* **Tool:** Local LLM (Phi-3, Gemma 2B, or Llama 3) via Ollama or Llama.cpp.
* **Action:** The LLM is given the full original sentence and the Top 10 candidates. It selects the one that fits best grammatically and contextually.
* **Prompt Pattern:** `"In the sentence 'The [original] jumped', choose the best 5-letter replacement for [original] from: [list]."`

---

## 3. Black-Box Interface (API Design)

The tool is designed to be imported and used with a single line of code.

```python
from nlce.engine import NLetterTransformer

# Initialize the black box (loads local models into memory)
# This will use the default models and database path.
# The user needs to make sure the database is built first.
engine = NLetterTransformer()

# Execute transformation
input_text = "The quick brown fox jumps over the lazy dog."
output = engine.transform(input_text, n=5)

print(output)
# Example Output may vary depending on the models and dictionary.
# A possible output could be: "there brisk brown beast leaps there sluggish hound."

# The user can also specify custom models and database path.
engine_custom = NLetterTransformer(
    db_path="path/to/your/dictionary.db",
    spacy_model="en_core_web_lg",
    st_model="paraphrase-MiniLM-L6-v2",
    ollama_model="llama3"
)
```

---

## 4. Key Implementation Rules

1. **Language Agnostic:** The dictionary and embedding model can be swapped (e.g., English, Esperanto, Japanese) without changing the core engine logic.
2. **Strict Constraint Enforcement:** No word leaves the engine unless `len(word) == n`.
3. **Local Fallbacks:** * If no -letter synonym is found, the engine attempts **"Compounding"** (merging two smaller words) or **"Padding"** (using a semantically neutral filler).
4. **Casing/Punctuation Persistence:** The engine must map the metadata of the input (e.g., "Word!" -> "Match!") back onto the output.

---

## 5. Development Roadmap

* **Phase 1:** Build the SQLite dictionary loader and basic -length filter.
* **Phase 2:** Integrate `sentence-transformers` for vector similarity.
* **Phase 3:** Create the Ollama/Llama.cpp wrapper for the final ranking step.
* **Phase 4:** Wrap the entire pipeline into a single, clean Python Class/Package.

---

**Would you like me to generate the actual Python boilerplate for the "Black-Box" class structure described in Section 3?**