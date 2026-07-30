"""
Diagnostic: checks what tokenizer class actually got loaded for BERTweet,
and shows how it tokenizes a simple sentence. Run this from inside
sentiment-analysis-api/ after installing requirements.

If the tokenizer class looks wrong, or the tokenized output is full of
[UNK] / <unk> tokens for ordinary English words, that confirms a
tokenizer mismatch as the root cause of BERTweet's bad predictions.
"""

from transformers import AutoTokenizer

CHECKPOINT = "cardiffnlp/bertweet-base-sentiment"
SAVED_DIR = "models/bertweet-sentiment"

test_sentence = "This is genuinely the best thing that has happened all week"

print("=" * 70)
print("1. Tokenizer loaded fresh from the original HuggingFace checkpoint")
print("=" * 70)
tok_fresh = AutoTokenizer.from_pretrained(CHECKPOINT)
print("Tokenizer class:", type(tok_fresh).__name__)
print("Is fast tokenizer:", tok_fresh.is_fast)
tokens = tok_fresh.tokenize(test_sentence)
print("Tokens:", tokens)
ids = tok_fresh.encode(test_sentence)
print("Token IDs:", ids)
unk_count = tokens.count(tok_fresh.unk_token)
print(f"UNK token count: {unk_count} / {len(tokens)}")

print()
print("=" * 70)
print("2. Tokenizer loaded from YOUR saved fine-tuned checkpoint")
print("=" * 70)
try:
    tok_saved = AutoTokenizer.from_pretrained(SAVED_DIR)
    print("Tokenizer class:", type(tok_saved).__name__)
    print("Is fast tokenizer:", tok_saved.is_fast)
    tokens2 = tok_saved.tokenize(test_sentence)
    print("Tokens:", tokens2)
    ids2 = tok_saved.encode(test_sentence)
    print("Token IDs:", ids2)
    unk_count2 = tokens2.count(tok_saved.unk_token)
    print(f"UNK token count: {unk_count2} / {len(tokens2)}")

    print()
    print("Same tokenizer class in both cases?", type(tok_fresh).__name__ == type(tok_saved).__name__)
    print("Same token IDs in both cases?", ids == ids2)
except Exception as e:
    print(f"Could not load saved tokenizer: {e}")
