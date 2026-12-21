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
        let (cpu, gpu) = if cycle % 2 == 0 {
            (run(false)?, run(true)?)
        } else {
            let gpu = run(true)?;
            (run(false)?, gpu)
        };
        assert_eq!(cpu.1, gpu.1, "proposal mismatch at {pos}");
        assert_eq!(cpu.2.gaps(), gpu.2.gaps());
        assert_eq!(cpu.2.leaves(), gpu.2.leaves());
        assert_eq!(cpu.3, gpu.3, "target mismatch at {pos}");
        if cycle >= 4 {
            samples.push([cpu.0, gpu.0]);
        }
        let (hits, leaf) = gpu.2.resolve(&gpu.1, &gpu.3);
        if let Some(row) = leaf {
            model.commit_leaf(pos + row, pos + hits)?;
        }
        anchor = gpu.3[leaf.unwrap_or(hits)];
        pos += hits + 1;
    }
    println!("paired_ms {}", serde_json::to_string(&samples)?);
    Ok(())
}
