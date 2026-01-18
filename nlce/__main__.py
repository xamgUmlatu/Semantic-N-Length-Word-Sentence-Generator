import argparse
from nlce.engine import NLetterTransformer

def main():
    """
    Command-line interface for the N-Letter Constraint Engine.
    """
    parser = argparse.ArgumentParser(description="N-Letter Constraint Engine (NLCE)")
    parser.add_argument("text", type=str, help="The input string to process.")
    parser.add_argument("-n", type=int, required=True, help="The desired word length.")
    parser.add_argument("--dict-path", type=str, default="nlce/data/dictionary.json", help="Path to the dictionary file.")
    parser.add_argument("--spacy-model", type=str, default="en_core_web_sm", help="Name of the spacy model to use.")
    parser.add_argument("--st-model", type=str, default="all-MiniLM-L6-v2", help="Name of the sentence-transformer model to use.")
    parser.add_argument("--ollama-model", type=str, default="gemma:2b", help="Name of the Ollama model to use.")
    
    args = parser.parse_args()
    
    engine = NLetterTransformer(
        dict_path=args.dict_path,
        spacy_model=args.spacy_model,
        st_model=args.st_model,
        ollama_model=args.ollama_model
    )
    
    new_sentence = engine.transform(args.text, args.n)
    
    print(new_sentence)

if __name__ == "__main__":
    main()
