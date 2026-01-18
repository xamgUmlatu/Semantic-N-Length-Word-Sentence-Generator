from nlce.engine import NLetterTransformer

def main():
    """
    A proof of concept script for the N-Letter Constraint Engine.
    """
    print("Initializing the N-Letter Constraint Engine...")
    try:
        engine = NLetterTransformer()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run 'python3 scripts/build_database.py' to build the dictionary database.")
        return

    sentences = [
        "This is a simple test sentence.",
        "The quick brown fox jumps over the lazy dog.",
        "Programming can be a lot of fun, but it can also be challenging."
    ]
    
    ns = [4, 5, 7]

    for i, sentence in enumerate(sentences):
        n = ns[i]
        print(f"\nOriginal sentence: '{sentence}'")
        print(f"Applying NLCE with n={n}...")
        
        try:
            new_sentence = engine.transform(sentence, n)
            print(f"Result: '{new_sentence}'")
        except Exception as e:
            print(f"An error occurred during transformation: {e}")

if __name__ == "__main__":
    main()

