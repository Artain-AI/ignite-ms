//! Vocabulary-cached tokenizer — per-worker instances with shared static cache
//! and per-worker runtime cache for dynamic word learning.
//!
//! Two strategies:
//!   - Cached (all encoder models): splits on whitespace, looks up each word in
//!     static/runtime cache, wraps in CLS/SEP. Works for both SentencePiece (▁prefix)
//!     and WordPiece (no prefix) tokenizers.
//!   - Direct (decoder models like Qwen/Mistral/LLaMA): delegates entirely to
//!     tokenizers::Tokenizer::encode(). No cache — these have 150K+ vocab and
//!     different subword logic.

use std::collections::HashMap;
use std::sync::Arc;

use tokenizers::Tokenizer;

use crate::cache;

const RUNTIME_CACHE_MAX: usize = 500_000;

/// Tokenizer strategy — determines how text is tokenized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerStrategy {
    /// Encoder models with ▁-prefixed vocab (SentencePiece/XLM/multilingual).
    CachedSentencePiece,
    /// Encoder models with WordPiece vocab (BERT/BGE/MiniLM/e5-v2).
    CachedWordPiece,
    /// Decoder models: use Tokenizer::encode() directly.
    Direct,
}

/// A tokenized message: token IDs + real length.
#[derive(Clone)]
pub struct TokenizedMessage {
    pub ids: Vec<u32>,
    pub len: usize,
}

/// Per-worker cached tokenizer. Owns a reference to the shared static cache
/// and maintains a local runtime cache for words seen during this run.
pub struct CachedTokenizer {
    tokenizer: Arc<Tokenizer>,
    static_cache: cache::SharedCache,
    runtime_cache: HashMap<String, Vec<u32>>,
    strategy: TokenizerStrategy,
    cls_id: u32,
    sep_id: u32,
    max_len: usize,
    key_buf: String,
    pub hits: u64,
    pub misses: u64,
    pub runtime_hits: u64,
}

impl CachedTokenizer {
    pub fn new(tokenizer: Arc<Tokenizer>, max_len: usize, cache: cache::SharedCache) -> Self {
        let strategy = detect_strategy(&tokenizer);
        let (cls_id, sep_id) = match strategy {
            TokenizerStrategy::CachedSentencePiece | TokenizerStrategy::CachedWordPiece => {
                let cls = tokenizer
                    .token_to_id("[CLS]")
                    .or_else(|| tokenizer.token_to_id("<s>"))
                    .unwrap_or(0);
                let sep = tokenizer
                    .token_to_id("[SEP]")
                    .or_else(|| tokenizer.token_to_id("</s>"))
                    .unwrap_or(2);
                (cls, sep)
            }
            TokenizerStrategy::Direct => (0, 0),
        };
        Self {
            tokenizer,
            static_cache: cache,
            runtime_cache: HashMap::with_capacity(32_768),
            strategy,
            cls_id,
            sep_id,
            max_len,
            key_buf: String::with_capacity(64),
            hits: 0,
            misses: 0,
            runtime_hits: 0,
        }
    }

    pub fn tokenize_one(&mut self, text: &str) -> TokenizedMessage {
        match self.strategy {
            TokenizerStrategy::CachedSentencePiece | TokenizerStrategy::CachedWordPiece => {
                self.tokenize_cached(text)
            }
            TokenizerStrategy::Direct => self.tokenize_direct(text),
        }
    }

    fn tokenize_cached(&mut self, text: &str) -> TokenizedMessage {
        let mut ids: Vec<u32> = Vec::with_capacity(self.max_len);
        ids.push(self.cls_id);

        let content_limit = self.max_len - 1;

        for word in text.split_whitespace() {
            if ids.len() >= content_limit {
                break;
            }

            let word_ids = self.lookup_word(word);
            let remaining = content_limit - ids.len();
            let take = word_ids.len().min(remaining);
            ids.extend_from_slice(&word_ids[..take]);
        }

        ids.push(self.sep_id);
        let len = ids.len();
        TokenizedMessage { ids, len }
    }

    fn tokenize_direct(&mut self, text: &str) -> TokenizedMessage {
        self.misses += 1;
        let enc = self.tokenizer.encode(text, true);
        match enc {
            Ok(encoding) => {
                let ids = encoding.get_ids().to_vec();
                let len = ids.len();
                TokenizedMessage { ids, len }
            }
            Err(_) => TokenizedMessage {
                ids: vec![0],
                len: 1,
            },
        }
    }

    fn lookup_word(&mut self, word: &str) -> Vec<u32> {
        // Build cache key: SentencePiece uses ▁prefix, WordPiece uses word as-is
        self.key_buf.clear();
        if self.strategy == TokenizerStrategy::CachedSentencePiece {
            self.key_buf.push('\u{2581}');
        }
        self.key_buf.push_str(word);

        // 1. Static cache (pre-built, shared across workers)
        if let Some(ids) = self.static_cache.get(&self.key_buf) {
            self.hits += 1;
            return ids.clone();
        }

        // 2. Runtime cache (per-worker, populated on first miss)
        if let Some(ids) = self.runtime_cache.get(&self.key_buf) {
            self.runtime_hits += 1;
            self.hits += 1;
            return ids.clone();
        }

        // 3. Full encode — pass key_buf for SentencePiece, bare word for WordPiece
        self.misses += 1;
        let encode_input = if self.strategy == TokenizerStrategy::CachedSentencePiece {
            self.key_buf.as_str()
        } else {
            word
        };
        let result = match self.tokenizer.encode(encode_input, false) {
            Ok(enc) => enc.get_ids().to_vec(),
            Err(_) => vec![3],
        };

        // Store in runtime cache (skip very long words — unlikely to repeat)
        if self.runtime_cache.len() < RUNTIME_CACHE_MAX && word.len() <= 45 {
            self.runtime_cache
                .insert(self.key_buf.clone(), result.clone());
        }

        result
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    pub fn runtime_cache_size(&self) -> usize {
        self.runtime_cache.len()
    }
}

/// Detect tokenizer type:
/// - Has ▁the/▁a in vocab → SentencePiece (XLM, multilingual-e5, etc.)
/// - Has [CLS] in vocab → WordPiece (BERT, BGE, MiniLM, e5-v2, etc.)
/// - Neither → Direct (decoder models)
fn detect_strategy(tokenizer: &Tokenizer) -> TokenizerStrategy {
    let has_sp_prefix = tokenizer.token_to_id("\u{2581}the").is_some()
        || tokenizer.token_to_id("\u{2581}a").is_some();

    if has_sp_prefix {
        return TokenizerStrategy::CachedSentencePiece;
    }

    let has_cls = tokenizer.token_to_id("[CLS]").is_some();
    if has_cls {
        return TokenizerStrategy::CachedWordPiece;
    }

    TokenizerStrategy::Direct
}
