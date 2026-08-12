//! SentencePiece BPE tokenizer, reimplemented in pure Rust from the
//! `tokenizer.vocab` dump (piece<TAB>score per line, line number = id).
//!
//! Replicates the subset of SentencePiece behaviour needle was trained with:
//! - add_dummy_prefix + space escaping to U+2581
//! - byte_fallback: bytes not covered by the vocab become `<0xXX>` pieces
//! - user-defined chat markers (`<|im_start|>` etc.) match atomically and are
//!   never merged across
//! - BPE merge priority = piece id (scores are 0, -1, -2, ... i.e. id order)

use std::collections::HashMap;

#[allow(dead_code)]
pub const PAD_ID: i64 = 0;
pub const EOS_ID: i64 = 1;
pub const BOS_ID: i64 = 2;

pub const CHAT_MARKERS: [&str; 10] = [
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tools>",
    "</tools>",
    "<tool_call>",
    "</tool_call>",
    "<tool_result>",
    "</tool_result>",
];

const SPACE_PIECE: char = '\u{2581}';

pub struct Tokenizer {
    /// id -> piece surface
    pieces: Vec<String>,
    /// piece -> id (BPE merge priority: lower id merges first)
    rank: HashMap<String, i64>,
}

impl Tokenizer {
    pub fn from_vocab(path: &str) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let mut pieces = Vec::new();
        let mut rank = HashMap::new();
        for (id, line) in text.lines().enumerate() {
            let piece = line.split('\t').next().unwrap_or("").to_string();
            rank.insert(piece.clone(), id as i64);
            pieces.push(piece);
        }
        Ok(Self { pieces, rank })
    }

    #[allow(dead_code)]
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    fn normalize(text: &str) -> String {
        let mut out = String::with_capacity(text.len() + 3);
        out.push(SPACE_PIECE); // add_dummy_prefix
        for ch in text.chars() {
            out.push(if ch == ' ' { SPACE_PIECE } else { ch });
        }
        out
    }

    /// Split normalized text into initial symbols: atomic chat markers,
    /// single characters, or `<0xXX>` byte-fallback pieces.
    fn initial_symbols(&self, norm: &str) -> Vec<String> {
        let mut syms = Vec::new();
        let mut rest = norm;
        while !rest.is_empty() {
            if let Some(m) = CHAT_MARKERS.iter().find(|m| rest.starts_with(**m)) {
                syms.push(m.to_string());
                rest = &rest[m.len()..];
                continue;
            }
            let ch = rest.chars().next().unwrap();
            let s = &rest[..ch.len_utf8()];
            if self.rank.contains_key(s) {
                syms.push(s.to_string());
            } else {
                for b in s.as_bytes() {
                    syms.push(format!("<0x{b:02X}>"));
                }
            }
            rest = &rest[ch.len_utf8()..];
        }
        syms
    }

    pub fn encode(&self, text: &str) -> Vec<i64> {
        let mut syms = self.initial_symbols(&Self::normalize(text));
        let atomic: std::collections::HashSet<&str> =
            CHAT_MARKERS.iter().copied().collect();
        // Greedy BPE: repeatedly merge the adjacent pair whose combined piece
        // has the lowest id (highest priority).
        loop {
            let mut best: Option<(usize, i64)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if atomic.contains(syms[i].as_str()) || atomic.contains(syms[i + 1].as_str())
                {
                    continue;
                }
                let merged = format!("{}{}", syms[i], syms[i + 1]);
                if let Some(&id) = self.rank.get(&merged) {
                    if best.map_or(true, |(_, bid)| id < bid) {
                        best = Some((i, id));
                    }
                }
            }
            match best {
                Some((i, _)) => {
                    let merged = format!("{}{}", syms[i], syms[i + 1]);
                    syms[i] = merged;
                    syms.remove(i + 1);
                }
                None => break,
            }
        }
        syms.iter().map(|s| self.rank[s]).collect()
    }

    pub fn decode(&self, ids: &[i64]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let piece = &self.pieces[id as usize];
            if let Some(hex) = piece
                .strip_prefix("<0x")
                .and_then(|h| h.strip_suffix('>'))
            {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    bytes.push(b);
                    continue;
                }
            }
            bytes.extend_from_slice(piece.as_bytes());
        }
        let text = String::from_utf8_lossy(&bytes);
        // strip the add_dummy_prefix marker, then unescape spaces
        text.strip_prefix(SPACE_PIECE)
            .unwrap_or(&text)
            .replace(SPACE_PIECE, " ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_sentencepiece_fixture() {
        let tok = Tokenizer::from_vocab("assets/tokenizer.vocab").unwrap();
        let fixture: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string("assets/tokenizer_fixture.json").unwrap(),
        )
        .unwrap();
        for case in fixture.as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            let want: Vec<i64> = case["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            assert_eq!(tok.encode(text), want, "encode mismatch for {text:?}");
            assert_eq!(tok.decode(&want), text, "decode mismatch for {text:?}");
        }
    }
}
