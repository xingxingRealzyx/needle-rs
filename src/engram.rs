//! Engram n-gram hash indices (exact port of architecture.engram_indices).
//!
//! For each table (order, head) and position t, hashes the n-gram ending at t
//! with a seeded FNV-like mixing function; the result selects a row of the
//! engram embedding table. Computed on the host with wrapping u32 arithmetic
//! and passed to the ONNX model as an input.

pub const ENGRAM_SEED: u32 = 0x9E3779B9;
pub const ENGRAM_PRIME: u32 = 0x01000193;

/// Returns `tokens.len() * (orders.len() * heads)` indices, row-major [T, S].
pub fn engram_indices(
    tokens: &[i64],
    orders: &[u32],
    heads: usize,
    slots: u32,
) -> Vec<i64> {
    let t = tokens.len();
    let tables = orders.len() * heads;
    let mut out = vec![0i64; t * tables];
    for (oi, &order) in orders.iter().enumerate() {
        for h in 0..heads {
            let seed = ENGRAM_SEED.wrapping_mul((oi * heads + h + 1) as u32);
            for pos in 0..t {
                let mut acc = seed;
                for j in 0..order as usize {
                    let v = if pos >= j { tokens[pos - j] as u32 } else { 0 };
                    acc = (acc ^ v).wrapping_mul(ENGRAM_PRIME);
                }
                acc ^= acc >> 15;
                out[pos * tables + oi * heads + h] = (acc % slots) as i64;
            }
        }
    }
    out
}
