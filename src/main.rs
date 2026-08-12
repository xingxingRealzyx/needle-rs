//! needle-rs: Needle 2 tool-calling inference demo in Rust.
//!
//! Two execution modes:
//! - single-graph (`--model foo.onnx`): each step recomputes the full
//!   sequence — simple, exact, matches needle's reference `generate()`.
//! - KV-cache pair (`--model foo` resolves to `foo.prefill.onnx` +
//!   `foo.step.onnx`): prefill once, then decode one token per step against
//!   the KV cache — the fast path.

mod engram;
mod tokenizer;

use anyhow::{Context, Result};
use clap::Parser;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use tokenizer::{Tokenizer, BOS_ID, EOS_ID};

// model geometry (assets/config.json)
const ENGRAM_ORDERS: [u32; 2] = [2, 3];
const ENGRAM_HEADS: usize = 2;
const ENGRAM_SLOTS: u32 = 8192;
const ENGRAM_TABLES: usize = 4; // orders * heads
/// engram history window: ENGRAM_CONV_TAPS * max(orders)
const HIST_WIN: usize = 12;

const DEFAULT_TOOLS: &str = r#"[{"name":"get_weather","description":"Get the current weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string","description":"city name"}},"required":["city"]}}]"#;

#[derive(Parser)]
#[command(about = "Needle 2 ONNX inference demo (tool calling)")]
struct Args {
    /// path to a single-graph .onnx, or a prefix resolving to
    /// <prefix>.prefill.onnx + <prefix>.step.onnx (KV-cache mode)
    #[arg(long, default_value = "assets/needle2.kv")]
    model: String,
    #[arg(long, default_value = "assets/tokenizer.vocab")]
    tokenizer: String,
    /// JSON array of tool schemas; defaults to a single get_weather tool
    #[arg(long)]
    tools: Option<String>,
    /// user query
    #[arg(long, default_value = "what's the weather in Lagos?")]
    query: String,
    #[arg(long, default_value_t = 256)]
    max_new: usize,
    /// ORT intra-op threads (0 = library default)
    #[arg(long, default_value_t = 0)]
    threads: usize,
}

fn build_session(path: &str, threads: usize) -> Result<Session> {
    // NOTE: ort's builder setters return errors that are not Send+Sync,
    // so map them into anyhow explicitly
    let mut builder = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    if threads > 0 {
        builder = builder
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    }
    builder.commit_from_file(path).with_context(|| path.to_string())
}

/// needle chat format (needle/model/finetune.py render_example)
fn render_prompt(tools_json: &str, query: &str) -> String {
    format!(
        "<|im_start|>user\n<tools>{tools_json}</tools>\n{query}<|im_end|>\n<|im_start|>assistant\n"
    )
}

fn argmax(logits: &[f32]) -> i64 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as i64
}

fn report(text: &str) {
    println!("{text}");
    if let Some(rest) = text.split("<tool_call>").nth(1) {
        if let Some(call) = rest.split("</tool_call>").next() {
            match serde_json::from_str::<serde_json::Value>(call) {
                Ok(parsed) => println!(
                    "parsed tool call:\n{}",
                    serde_json::to_string_pretty(&parsed).unwrap()
                ),
                Err(e) => eprintln!("tool_call JSON parse failed: {e}"),
            }
        }
    }
}

/// single-graph mode: full-sequence recompute per token
fn run_single(session: &mut Session, tok: &Tokenizer, ids: &mut Vec<i64>, max_new: usize) {
    let prompt_len = ids.len();
    let t0 = std::time::Instant::now();
    let mut steps = 0;
    for _ in 0..max_new {
        let t = ids.len();
        let idx = engram::engram_indices(ids, &ENGRAM_ORDERS, ENGRAM_HEADS, ENGRAM_SLOTS);
        let outputs = session
            .run(ort::inputs![
                "tokens" => Tensor::from_array((vec![1usize, t], ids.clone())).unwrap(),
                "engram_idx" => Tensor::from_array((vec![1usize, t, ENGRAM_TABLES], idx)).unwrap()
            ])
            .unwrap();
        let (shape, logits) = outputs["logits"].try_extract_tensor::<f32>().unwrap();
        let vocab = shape[2] as usize;
        let next = argmax(&logits[(t - 1) * vocab..t * vocab]);
        drop(outputs);
        if next == EOS_ID {
            break;
        }
        ids.push(next);
        steps += 1;
    }
    let dt = t0.elapsed().as_secs_f64();
    eprintln!("decode: {steps} tokens in {dt:.2}s ({:.1} tok/s)", steps as f64 / dt);
    report(&tok.decode(&ids[prompt_len..]));
}

/// extract an output tensor as owned (shape, data)
fn take(outputs: &ort::session::SessionOutputs, name: &str) -> (Vec<usize>, Vec<f32>) {
    let (shape, data) = outputs[name].try_extract_tensor::<f32>().unwrap();
    (shape.iter().map(|&d| d as usize).collect(), data.to_vec())
}

/// KV-cache mode: prefill once, then one step per token
fn run_kv(
    prefill: &mut Session,
    step: &mut Session,
    tok: &Tokenizer,
    ids: &mut Vec<i64>,
    max_new: usize,
) {
    let prompt_len = ids.len();
    let t0 = std::time::Instant::now();
    let t = ids.len();
    let idx = engram::engram_indices(ids, &ENGRAM_ORDERS, ENGRAM_HEADS, ENGRAM_SLOTS);
    let mut next;
    let (mut kshape, mut pk): (Vec<usize>, Vec<f32>);
    let (mut vshape, mut pv): (Vec<usize>, Vec<f32>);
    {
        let outputs = prefill
            .run(ort::inputs![
                "tokens" => Tensor::from_array((vec![1usize, t], ids.clone())).unwrap(),
                "engram_idx" => Tensor::from_array((vec![1usize, t, ENGRAM_TABLES], idx)).unwrap()
            ])
            .unwrap();
        let (shape, logits) = outputs["logits"].try_extract_tensor::<f32>().unwrap();
        let vocab = shape[2] as usize;
        next = argmax(&logits[(t - 1) * vocab..t * vocab]);
        let k = take(&outputs, "present_k");
        let v = take(&outputs, "present_v");
        kshape = k.0;
        pk = k.1;
        vshape = v.0;
        pv = v.1;
    }
    let prefill_dt = t0.elapsed().as_secs_f64();
    eprintln!(
        "prefill: {t} tokens in {prefill_dt:.2}s ({:.0} tok/s)",
        t as f64 / prefill_dt
    );

    let t1 = std::time::Instant::now();
    let mut steps = 0;
    for _ in 0..max_new {
        if next == EOS_ID {
            break;
        }
        ids.push(next);
        // last-W token window (+validity) for the engram n-gram/conv history
        let mut win: Vec<i64> = ids[ids.len().saturating_sub(HIST_WIN)..].to_vec();
        let mut valid = vec![1.0f32; win.len()];
        while win.len() < HIST_WIN {
            win.insert(0, 0);
            valid.insert(0, 0.0);
        }
        let idx = engram::engram_indices(&win, &ENGRAM_ORDERS, ENGRAM_HEADS, ENGRAM_SLOTS);
        let outputs = step
            .run(ort::inputs![
                "token" => Tensor::from_array((vec![1usize, 1], vec![next])).unwrap(),
                "eng_idx_win" => Tensor::from_array((vec![1usize, HIST_WIN, ENGRAM_TABLES], idx)).unwrap(),
                "hist_valid" => Tensor::from_array((vec![1usize, HIST_WIN], valid)).unwrap(),
                "past_k" => Tensor::from_array((kshape.clone(), pk.clone())).unwrap(),
                "past_v" => Tensor::from_array((vshape.clone(), pv.clone())).unwrap()
            ])
            .unwrap();
        let (shape, logits) = outputs["logits"].try_extract_tensor::<f32>().unwrap();
        let vocab = shape[2] as usize;
        next = argmax(&logits[(shape[1] as usize - 1) * vocab..]);
        let k = take(&outputs, "present_k");
        let v = take(&outputs, "present_v");
        drop(outputs);
        kshape = k.0;
        pk = k.1;
        vshape = v.0;
        pv = v.1;
        steps += 1;
    }
    let dt = t1.elapsed().as_secs_f64();
    eprintln!("decode: {steps} tokens in {dt:.2}s ({:.1} tok/s)", steps as f64 / dt);
    report(&tok.decode(&ids[prompt_len..]));
}

fn main() -> Result<()> {
    let args = Args::parse();
    let tok = Tokenizer::from_vocab(&args.tokenizer)?;
    let tools_json = match &args.tools {
        Some(path) => {
            // re-serialize compactly, matching the training-time rendering
            let v: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(path)?)?;
            serde_json::to_string(&v)?
        }
        None => DEFAULT_TOOLS.to_string(),
    };
    let prompt = render_prompt(&tools_json, &args.query);
    eprintln!("prompt:\n{prompt}");
    let mut ids: Vec<i64> = std::iter::once(BOS_ID)
        .chain(tok.encode(&prompt))
        .collect();
    eprintln!("prompt tokens: {}", ids.len());

    if args.model.ends_with(".onnx") {
        let mut session = build_session(&args.model, args.threads)?;
        run_single(&mut session, &tok, &mut ids, args.max_new);
    } else {
        let prefill_path = format!("{}.prefill.onnx", args.model);
        let step_path = format!("{}.step.onnx", args.model);
        let mut prefill = build_session(&prefill_path, args.threads)?;
        let mut step = build_session(&step_path, args.threads)?;
        run_kv(&mut prefill, &mut step, &tok, &mut ids, args.max_new);
    }
    Ok(())
}
