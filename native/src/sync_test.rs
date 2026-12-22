//! Replay identical verification tiles to isolate the host/device boundary.
//! This test reports timings without a speed assertion. Run with --nocapture.
use super::*;

#[test]
#[ignore = "requires Glimmer weights and 20 GB of Metal memory"]
fn compare_draft_submissions() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let text = "Write a Rust function that merges sorted lists of time intervals. Explain the complexity and include two unit tests.";
    let messages = json!([{"role":"user","content":text}]);
    let tok = Tokenizer::from_file(root.join(TOK)).map_err(|e| anyhow!(e))?;
    let tokens = tok
        .encode(prompt::render(&messages)?, false)
        .map_err(|e| anyhow!(e))?;
    let mut model = gpu::Model::new(&root.join(WEIGHTS), 8192, Some(&root.join(DRAFT_PATH)))?;
    let mut pos = tokens.len();
    let mut anchor = model.eval(tokens.get_ids(), 0, 1)?[0];
    let mut samples = Vec::new();

    // Both paths overwrite only speculative rows at pos and beyond.
    // Alternate their order and commit the shared prediction only once.
    for cycle in 0..64 {
        let run = |chained| -> Result<_> {
            let start = Instant::now();
            let mut batch = vec![anchor];
            let (plan, target) = if chained {
                model.verify_draft(&mut batch, pos, 7, true, &mut Default::default())?
            } else {
                let (ids, plan) = model
                    .draft
                    .as_ref()
                    .unwrap()
                    .propose(&model, pos, anchor, 7, true)?;
                batch.extend(ids);
                let verified = model.forward(&batch, pos, 8, None, plan)?;
                (plan, verified)
            };
            Ok((start.elapsed().as_secs_f64() * 1e3, batch, plan, target))
        };
        let (cpu, mut gpu) = if cycle % 2 == 0 {
            (run(false)?, run(true)?)
        } else {
            let gpu = run(true)?;
            (run(false)?, gpu)
        };
        assert_eq!(cpu.1, gpu.1, "proposal mismatch at {pos}");
        assert_eq!(cpu.2, gpu.2);
        assert_eq!(cpu.3, gpu.3, "target mismatch at {pos}");
        if cycle >= 4 {
            samples.push([cpu.0, gpu.0]);
        }
        let (hits, _) = gpu.2.resolve(&mut gpu.1, &mut gpu.3, |from, to| {
            model.commit_row(pos + from, pos + to)
        })?;
        anchor = gpu.3[hits];
        pos += hits + 1;
    }
    println!("paired_ms {}", serde_json::to_string(&samples)?);
    Ok(())
}

/// Cost of a verification pass by row count, and of a draft by noise block.
/// Reports medians only. The adaptive width depends on this curve.
#[test]
#[ignore = "requires Glimmer weights and 20 GB of Metal memory"]
fn pass_cost_curve() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut model = gpu::Model::new(&root.join(WEIGHTS), 8192, Some(&root.join(DRAFT_PATH)))?;
    let ids: Vec<u32> = (0..600).map(|i| 1000 + i * 37 % 9000).collect();
    model.reserve(1024, 0)?;
    model.eval(&ids[..512], 0, 0)?;
    let widths = [1, 2, 4, 6, 7, 8, 9, 10, 12, 14, 15, 16, 24, 32];
    let mut target = vec![Vec::new(); widths.len()];
    let mut draft = vec![Vec::new(); 16];
    for round in 0..14 {
        for (i, &n) in widths.iter().enumerate() {
            let start = Instant::now();
            model.eval(&ids[512..512 + n], 512, n)?;
            if round >= 2 {
                target[i].push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        for n in [2, 4, 8, 12, 16] {
            let start = Instant::now();
            model
                .draft
                .as_ref()
                .unwrap()
                .propose(&model, 512, ids[512], n - 1, false)?;
            if round >= 2 {
                draft[n - 1].push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    for (n, v) in widths.iter().zip(&mut target) {
        println!("target rows {n:2} {:.2} ms", median(v));
    }
    for n in [2, 4, 8, 12, 16] {
        println!("draft rows {n:2} {:.2} ms", median(&mut draft[n - 1]));
    }
    Ok(())
}

/// Split a chained pass into encode, GPU and remaining wait time, and
/// measure how an idle gap affects the next command.
#[test]
#[ignore = "requires Glimmer weights and 20 GB of Metal memory"]
fn pass_overhead() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut model = gpu::Model::new(&root.join(WEIGHTS), 8192, Some(&root.join(DRAFT_PATH)))?;
    let ids: Vec<u32> = (0..600).map(|i| 1000 + i * 37 % 9000).collect();
    model.reserve(1024, 0)?;
    model.eval(&ids[..512], 0, 0)?;
    for gap in [0u64, 2000, 5000] {
        if env::var_os("KEEP").is_some() {
            model.keep_resident();
        }
        let mut rows = Vec::new();
        for _ in 0..if gap == 0 { 24 } else { 4 } {
            std::thread::sleep(std::time::Duration::from_millis(gap));
            let start = Instant::now();
            let mut batch = vec![ids[512]];
            model.verify_draft(&mut batch, 512, 7, true, &mut Default::default())?;
            let wall = start.elapsed().as_secs_f64() * 1e3;
            let [encode, gpu] = gpu::PASS_TIMES.with(|t| t.get());
            rows.push([wall, encode, gpu, wall - encode - gpu]);
        }
        let med: [f64; 4] = std::array::from_fn(|k| {
            let mut v: Vec<_> = rows.iter().map(|r| r[k]).collect();
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        });
        println!(
            "gap {gap:4} ms: wall {:.2} encode {:.2} gpu {:.2} other {:.2}",
            med[0], med[1], med[2], med[3]
        );
    }
    Ok(())
}

/// Rotate the release path (variant 0) with test variants on identical
/// passes and report paired differences. Variant 1 uses a serial encoder.
/// Variant 10 uses the pair kernel for target attention. VARIANTS is a comma-separated list,
/// ROUNDS sets the sample count. ROWS=0 times a chained draft pass. Any other
/// value times the target alone.
#[test]
#[ignore = "requires Glimmer weights and 20 GB of Metal memory"]
fn paired_variants() -> Result<()> {
    let setting = |key: &str, default: &str| env::var(key).unwrap_or(default.into());
    let rounds: usize = setting("ROUNDS", "40").parse()?;
    let rows: usize = setting("ROWS", "0").parse()?;
    // Positions past the prompt use zeroed KV rows. Their cost is the same.
    let pos: usize = setting("POS", "512").parse()?;
    let mut variants = vec![0u32];
    for v in setting("VARIANTS", "1").split(',') {
        variants.push(v.parse()?);
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut model = gpu::Model::new(
        &root.join(WEIGHTS),
        (pos + 1024).max(8192),
        Some(&root.join(DRAFT_PATH)),
    )?;
    let ids: Vec<u32> = (0..1200).map(|i| 1000 + i * 37 % 9000).collect();
    model.reserve(pos + 1024, 0)?;
    model.eval(&ids[..512], 0, 0)?;
    let count = variants.len();
    let mut times = vec![Vec::new(); count];
    let mut mismatches = vec![0; count];
    for round in 0..rounds + 3 {
        let mut sample = vec![0.; count];
        // Variant 0 runs at a rotating position. Compare outputs afterward.
        let mut outputs = vec![Vec::new(); count];
        for step in 0..count {
            let k = (round + step) % count;
            gpu::VARIANT.set(variants[k]);
            let start = Instant::now();
            outputs[k] = if rows == 0 {
                let mut batch = vec![ids[512]];
                model
                    .verify_draft(&mut batch, pos, 7, true, &mut Default::default())?
                    .1
            } else {
                model.eval(&ids[512..512 + rows], pos, 1)?
            };
            sample[k] = start.elapsed().as_secs_f64() * 1e3;
        }
        for k in 0..count {
            mismatches[k] += usize::from(outputs[k] != outputs[0]);
            if round >= 3 {
                times[k].push(sample[k]);
            }
        }
    }
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    for (k, v) in times.iter().enumerate() {
        let delta: Vec<_> = v.iter().zip(&times[0]).map(|(a, b)| a - b).collect();
        println!(
            "pos {pos} rows {rows} variant {:3}: {:.2} ms, {:+.2} ms vs release, slower {}/{rounds}, output mismatches {}",
            variants[k],
            median(v.clone()),
            median(delta.clone()),
            delta.iter().filter(|d| **d > 0.).count(),
            mismatches[k]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires both Glimmer GGUF files, 20 GB Metal memory and 500 MB of temporary space"]
fn idle_work_prepares_the_next_day_and_saves_the_chat() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    env::set_current_dir(root)?;
    let work = tempfile::tempdir()?;
    for (name, value) in [("PERSIST_KV", "1"), ("DRAFT", "7"), ("LOOKUP", "1")] {
        env::set_var(name, value);
    }
    env::set_var("KV_DIR", work.path().join("kv"));
    let mut engine = Engine::new()?;
    let tools = json!([{"type":"function","function":{
        "name":"read","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}
    }}]);
    let ask = |engine: &mut Engine, question: &str| -> Result<(String, usize)> {
        let messages = json!([
            {"role":"system","content":"You are a careful assistant."},
            {"role":"user","content":question}
        ]);
        let mut reply = String::new();
        let (usage, _) = engine.generate_with_tools(&messages, &tools, 40, |delta| {
            reply.push_str(&format!("{delta:?}"));
            Ok(())
        })?;
        let cached = usage["prompt_tokens_details"]["cached_tokens"].as_u64();
        Ok((reply, cached.unwrap() as usize))
    };
    let (expected, cached) = ask(&mut engine, "Name three colors.")?;
    assert_eq!(cached, 0);

    // Date the stored system prompt back. Only its tokens matter here.
    let store = engine.store.clone().unwrap();
    let today = store.last_shared(PREPARE_MAX_AGE)?.unwrap();
    let text = engine.tokenizer.decode(&today, false).unwrap();
    let old = prompt::redate(&text, "1999-01-01").unwrap();
    let old = engine.tokenizer.encode(old, false).unwrap();
    store.save(&engine.model, old.get_ids(), cache::Kind::Shared)?;
    store.forget(&today)?;

    // A long chat in memory reaches the disk before the preparation.
    let long = "The tide rises at six. ".repeat(60);
    ask(&mut engine, &long)?;
    assert_eq!(engine.idle_delay(), SAVE_DELAY);
    engine.idle()?;
    assert!(engine.unsaved.is_none() && engine.saved > today.len() + 256);

    // Without tools, the prompt has another beginning.
    let other = json!([{"role":"user","content":"Hello"}]);
    engine.generate_with_tools(&other, &Value::Null, 4, |_| Ok(()))?;
    engine.last_request = Instant::now().checked_sub(PREPARE_DELAY).unwrap();
    engine.idle()?;
    assert!(engine.preparing.is_some());
    while engine.idle_delay().is_zero() {
        engine.idle()?;
    }
    assert_eq!(engine.history, today);
    let (reply, cached) = ask(&mut engine, "Name three colors.")?;
    assert_eq!((reply, cached), (expected, today.len()));
    let (_, cached) = ask(&mut engine, &long)?;
    assert!(cached > today.len() + 256);
    Ok(())
}
