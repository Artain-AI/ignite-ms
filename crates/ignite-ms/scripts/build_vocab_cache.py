"""Build a vocabulary cache from a tokenizer's vocabulary or corpus.

Two modes:
  1. Tokenizer-only (default): pre-tokenizes words from tokenizer vocab.
     Fast, ~230K entries, ~94% hit rate on typical data.
  2. Corpus mode (--corpus): extracts words from a JSONL file,
     pre-tokenizes top N by frequency. ~1.5M entries, ~99% hit rate.

Requires: python3, tokenizers

Usage:
    python3 build_vocab_cache.py --tokenizer tokenizer.json --output vocab_cache.bin
    python3 build_vocab_cache.py --tokenizer tokenizer.json --output vocab_cache.bin \
        --corpus msmarco.jsonl --prefix "passage: " --max-texts 2000000 --top-words 1500000
"""

import argparse
import json
import struct
import sys
import os
from collections import Counter

from tokenizers import Tokenizer


CACHE_MAGIC = b"IMSVCACH"
CACHE_VERSION = 1


def detect_tokenizer_type(tok, vocab):
    """Detect if this is a SentencePiece or WordPiece tokenizer."""
    has_sp_prefix = any(t.startswith("▁") and len(t) > 1 for t in list(vocab.keys())[:5000])
    has_cls = "[CLS]" in vocab
    if has_sp_prefix:
        return "sentencepiece"
    if has_cls:
        return "wordpiece"
    return "unknown"


def build_vocab_cache(tokenizer_path: str, output_path: str) -> None:
    tok = Tokenizer.from_file(tokenizer_path)
    tok.no_padding()
    tok.no_truncation()
    vocab = tok.get_vocab()
    cache = {}

    tok_type = detect_tokenizer_type(tok, vocab)
    print(f"[vocab_cache] tokenizer vocab size: {len(vocab)}, type: {tok_type}", file=sys.stderr)

    if tok_type == "wordpiece":
        # WordPiece (BERT/BGE/MiniLM/e5-v2): cache bare words without prefix.
        # In tokenize.rs, lookup key is the bare word itself.
        word_tokens = []
        for token in vocab:
            # Skip special tokens, subwords (##xxx), and single chars
            if token.startswith("[") or token.startswith("##") or len(token) < 2:
                continue
            if len(token) <= 45 and any(c.isalpha() for c in token):
                word_tokens.append(token)

        print(f"[vocab_cache] word tokens to cache: {len(word_tokens)}", file=sys.stderr)

        for i, word in enumerate(word_tokens):
            enc = tok.encode(word, add_special_tokens=False)
            if enc.ids:
                cache[word] = enc.ids
            if (i + 1) % 100000 == 0:
                print(f"[vocab_cache]   progress: {i+1}/{len(word_tokens)}", file=sys.stderr)

        # Also cache common multi-subword words by encoding them
        # These are words that split into ##-prefixed continuations
        for token in vocab:
            if token.startswith("##") and len(token) > 2:
                # The root word without ## is already handled above
                continue

    else:
        # SentencePiece: cache ▁-prefixed entries (original behavior)
        word_tokens = []
        for token in vocab:
            if token.startswith("▁") and len(token) > 1:
                word = token[1:]
                if len(word) <= 45 and any(c.isalpha() for c in word):
                    word_tokens.append(token)

        print(f"[vocab_cache] word tokens to cache: {len(word_tokens)}", file=sys.stderr)

        for i, key in enumerate(word_tokens):
            enc = tok.encode(key, add_special_tokens=False)
            if enc.ids:
                cache[key] = enc.ids
            if (i + 1) % 100000 == 0:
                print(f"[vocab_cache]   progress: {i+1}/{len(word_tokens)}", file=sys.stderr)

        # Also add common subword fragments
        for token, token_id in vocab.items():
            if not token.startswith("▁") and len(token) >= 2 and len(token) <= 20:
                if any(c.isalpha() for c in token) and token not in cache:
                    enc = tok.encode(token, add_special_tokens=False)
                    if enc.ids:
                        cache[token] = enc.ids

    # Add normalized placeholder tokens used by ignite-ms normalizer
    placeholders = ["<url>", "<email>", "<hash>", "<hex>", "<num>",
                    "<version>", "<ref>", "<user>", "<sub>", "<path>"]
    for ph in placeholders:
        if tok_type == "sentencepiece":
            key = "▁" + ph
        else:
            key = ph
        enc = tok.encode(key, add_special_tokens=False)
        if enc.ids:
            cache[key] = enc.ids

    print(f"[vocab_cache] total cache entries: {len(cache)}", file=sys.stderr)

    # Write binary format
    with open(output_path, "wb") as f:
        f.write(CACHE_MAGIC)
        f.write(struct.pack("<I", CACHE_VERSION))
        f.write(struct.pack("<Q", len(cache)))
        for key, ids in cache.items():
            key_bytes = key.encode("utf-8")
            f.write(struct.pack("<I", len(key_bytes)))
            f.write(key_bytes)
            f.write(struct.pack("<I", len(ids)))
            for token_id in ids:
                f.write(struct.pack("<I", token_id))

    size_mb = os.path.getsize(output_path) / 1e6
    print(f"[vocab_cache] saved {output_path} ({size_mb:.1f} MB, {len(cache)} entries)", file=sys.stderr)


def build_corpus_cache(tokenizer_path: str, corpus_path: str, output_path: str,
                       prefix: str = "", max_texts: int = 2_000_000,
                       top_words: int = 1_500_000) -> None:
    tok = Tokenizer.from_file(tokenizer_path)
    tok.no_padding()
    tok.no_truncation()
    vocab = tok.get_vocab()

    tok_type = detect_tokenizer_type(tok, vocab)
    print(f"[vocab_cache] corpus mode: {corpus_path}", file=sys.stderr)
    print(f"[vocab_cache] tokenizer type: {tok_type}, prefix: '{prefix}'", file=sys.stderr)

    words = Counter()
    count = 0
    with open(corpus_path) as f:
        for line in f:
            try:
                obj = json.loads(line)
                text = obj.get("text", "")
            except (json.JSONDecodeError, TypeError):
                text = line.strip()
            if not text:
                continue
            text = prefix + text.lower()
            for w in text.split():
                if len(w) <= 45 and any(c.isalpha() for c in w):
                    words[w] += 1
            count += 1
            if count >= max_texts:
                break

    print(f"[vocab_cache] extracted {len(words)} unique words from {count} texts", file=sys.stderr)

    cache = {}
    for i, (word, _) in enumerate(words.most_common(top_words)):
        if not word or len(word) > 45 or word.isdigit():
            continue
        if tok_type == "sentencepiece":
            key = "▁" + word
        else:
            key = word
        if key in cache:
            continue
        enc = tok.encode(key, add_special_tokens=False)
        if enc.ids:
            cache[key] = enc.ids
        if (i + 1) % 500000 == 0:
            print(f"[vocab_cache]   progress: {i+1}/{min(top_words, len(words))}", file=sys.stderr)

    # Add normalized placeholder tokens
    placeholders = ["<url>", "<email>", "<hash>", "<hex>", "<num>",
                    "<version>", "<ref>", "<user>", "<sub>", "<path>"]
    for ph in placeholders:
        if tok_type == "sentencepiece":
            key = "▁" + ph
        else:
            key = ph
        enc = tok.encode(key, add_special_tokens=False)
        if enc.ids:
            cache[key] = enc.ids

    print(f"[vocab_cache] total cache entries: {len(cache)}", file=sys.stderr)

    with open(output_path, "wb") as f:
        f.write(CACHE_MAGIC)
        f.write(struct.pack("<I", CACHE_VERSION))
        f.write(struct.pack("<Q", len(cache)))
        for key, ids in cache.items():
            key_bytes = key.encode("utf-8")
            f.write(struct.pack("<I", len(key_bytes)))
            f.write(key_bytes)
            f.write(struct.pack("<I", len(ids)))
            for token_id in ids:
                f.write(struct.pack("<I", token_id))

    size_mb = os.path.getsize(output_path) / 1e6
    print(f"[vocab_cache] saved {output_path} ({size_mb:.1f} MB, {len(cache)} entries)", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--corpus", help="JSONL corpus file for frequency-based cache")
    parser.add_argument("--prefix", default="", help="Text prefix (e.g. 'passage: ')")
    parser.add_argument("--max-texts", type=int, default=2_000_000)
    parser.add_argument("--top-words", type=int, default=1_500_000)
    args = parser.parse_args()
    if args.corpus:
        build_corpus_cache(args.tokenizer, args.corpus, args.output,
                           prefix=args.prefix, max_texts=args.max_texts,
                           top_words=args.top_words)
    else:
        build_vocab_cache(args.tokenizer, args.output)
