//! The engine's commands for this model: `verify`, `mtp`, `against`, `back`, `run` and the
//! rest (`command`).

use super::*;

/// Whether the file is (one of the files of) a qwen4exp model.
pub fn is(path: &Path) -> bool {
    crate::sources::read_model(path).is_ok_and(|g| g.strings.get("general.architecture").is_some_and(|a| a == "qwen4exp"))
}

/// Whether this file's commands (`command`) run the file: a qwen4exp. A file that cannot be read is an error
/// that says why.
pub fn runs(path: &Path) -> io::Result<bool> {
    Ok(crate::sources::read_model(path)?.strings.get("general.architecture").is_some_and(|a| a == "qwen4exp"))
}

pub(super) fn most_likely(logits: &[f32]) -> u32 {
    crate::sampling::most_likely(logits).0
}

/// Opens the model as the commands do: from args[1], its tiers from the warm-up trace `warm`,
/// at most --vram-gb of experts in VRAM (default: what its budget leaves) and --ram-gb in RAM
/// (default 20), room for `ctx` positions and for batches of --batch (default `batch`); with
/// --head FILE, the head that drafts further tokens beside it (`head_flags`). Says what
/// went where. With --top-k K the indexer keeps K positions in place of the file's 2,048 (the
/// budget-of-8 gate's flag): the checks' meaning of it, not `run`'s.
fn open(args: &[String], warm: &Path, ctx: usize, batch: usize) -> io::Result<Qwen4> {
    let budget = args.iter().position(|a| a == "--top-k").map(|i| args[i + 1].parse::<f64>().unwrap_or_else(|_| panic!("--top-k needs a number")) as usize);
    open_budget(args, warm, ctx, batch, budget)
}

/// `open` with the indexer's budget given (`None`: the file's). `run` opens with `None`: its
/// --top-k is the sampler's, as `chat`'s and the server's is. Until 2026-12-06 `run` read it as
/// the budget too, so a run drawn with --top-k 20 kept 20 positions of its sparse attention's
/// 2,048 and was faster and other than the model (results/README.md, "The drawn runs' budget").
fn open_budget(args: &[String], warm: &Path, ctx: usize, batch: usize, budget: Option<usize>) -> io::Result<Qwen4> {
    let number = |name: &str, default: f64| args.iter().position(|a| a == name).map_or(default, |i| args[i + 1].parse().unwrap_or_else(|_| panic!("{name} needs a number")));
    let t0 = Instant::now();
    let lru = args.windows(2).any(|pair| pair[0] == "--keep" && pair[1] == "lru");
    let (head, sure) = draft::head_choice(args, Path::new(&args[1]))?;
    let mut m = Qwen4::open_with(Path::new(&args[1]), &Trace::read(warm)?, number("--vram-gb", f64::INFINITY) * 1e9, (number("--ram-gb", 20.0) * 1e9) as usize, ctx, number("--batch", batch as f64) as usize, budget, !lru, head.as_ref().map(|(file, draft, copied)| (file.as_path(), *draft, *copied)))?;
    m.sure = sure;
    m.still = args.iter().any(|a| a == "--still");
    m.moves = number("--moves", m.moves as f64) as usize;
    if args.iter().any(|a| a == "--warm-written") {
        m.written_from(&Trace::read(warm)?);
    }
    m.long = number("--long", m.long as f64) as usize;
    if args.iter().any(|a| a == "--scratch-from") {
        m.scratch_from = Some(number("--scratch-from", SCRATCH_FROM as f64) as usize);
    }
    m.trades = number("--trades", m.trades as f64) as usize;
    if args.iter().any(|a| a == "--no-wait") {
        m.never_wait(number("--no-wait", 0.0) as usize, number("--wanted", 1.0) as usize)?;
        (m.stand, m.wait, m.share) = (number("--stand", m.stand as f64) as u32, number("--wait-heaviest", m.wait as f64) as u32, number("--wait-share", 0.0) as f32);
        println!("never waiting: stand-in rule {}, the {} heaviest picks waited for{}, admitted the {}th time wanted", m.stand, m.wait, if m.share > 0.0 { format!(" if their weight is at least {}", m.share) } else { String::new() }, m.wanted);
    }
    let (slots, locked) = m.ram();
    println!("loaded in {:.1} s: {} experts in VRAM, room for {slots} in RAM{}", t0.elapsed().as_secs_f64(), m.in_vram, if locked { " (locked)" } else { " (NOT locked)" });
    m.gpu.watch("the load's end");
    if let Some((budget, used)) = m.vram {
        println!("  VRAM: {:.2} GB used of a budget of {:.2} GB, keys and values for {} positions{}, batches of up to {}", used as f64 / 1e9, budget as f64 / 1e9, m.ctx, if m.kv16 { " in 16 bits" } else { "" }, m.batch_max);
    }
    if let Some(line) = m.leaving() {
        println!("{line}");
    }
    if let Some(line) = m.lending() {
        println!("{line}");
    }
    if m.draft > 0 {
        println!("  writing with the head: {}", m.drafting());
    }
    // --vram-gb pins the hot set only while VRAM has room for all it asks for. Past that the
    // hot set is what free VRAM holds at this load, a few experts more or fewer each time, and
    // an expert the CPU computes in one run and the GPU in another shows in the last bits.
    let pin = number("--vram-gb", f64::INFINITY) * 1e9 / m.store.expert_bytes() as f64;
    if pin.is_finite() && m.in_vram < (pin as usize).min(m.layers * m.experts) {
        println!("  --vram-gb asks for {} experts in VRAM and it has room for {}: the hot set is NOT pinned, and no two such runs give the same bits", pin as usize, m.in_vram);
    }
    Ok(m)
}

/// The speed of what `s` counts, and where its time went.
fn report(what: &str, s: &Stats, seconds: f64) {
    let reads = (s.from_vram + s.from_ram + s.from_ssd).max(1) as f64;
    let per = |v: f64| v / s.tokens.max(1) as f64;
    println!("{what}: {} tokens in {seconds:.1} s = {:.2} tok/s", s.tokens, s.tokens as f64 / seconds);
    println!("  expert reads: VRAM {:.1}%, RAM {:.1}%, SSD {:.1}%", 100.0 * s.from_vram as f64 / reads, 100.0 * s.from_ram as f64 / reads, 100.0 * s.from_ssd as f64 / reads);
    println!("  ms per token: GPU and hand-offs {:.1}, SSD {:.1}, CPU experts {:.1}", 1e3 * per(s.gpu), 1e3 * per(s.ssd), 1e3 * per(s.cpu_experts));
    println!("  per token: {:.1} picks of experts read from the SSD, {:.2} waited for while on their way", per(s.from_ssd as f64), per(s.late as f64));
    if s.substitutes > 0 {
        println!("  per token: {:.1} picks wanted and not held ({:.1}% of picks)", per(s.substitutes as f64), 100.0 * s.substitutes as f64 / reads);
    }
    if s.moves > 0 {
        println!("  {} experts moved into VRAM", s.moves);
    }
}

/// The whole model against the lab's reference, token by token, or in batches with --batch.
/// With --steps N the first N tokens are written ones (`step`), the rest a prompt after them:
/// a batch then trades by what was written (`standing`), with experts a step moved. CHECK.bin (`python lab/qwen4.py model-check`): six u32 (layers, tokens, width, vocabulary,
/// experts used, experts), the tokens, then for every token and layer h′ (f32), for every token
/// and layer the picks (u16, best first), for every token and layer h (f32), for every token the
/// log-softmax of the logits.
fn verify(args: &[String], warm: &Path, check: &Path) -> io::Result<()> {
    let file = std::fs::read(check)?;
    let word = |i: usize| u32::from_le_bytes(file[4 * i..4 * i + 4].try_into().unwrap()) as usize;
    let [layers, tokens, d, vocab, used, experts] = [0, 1, 2, 3, 4, 5].map(word);
    let ids: Vec<u32> = (0..tokens).map(|t| word(6 + t) as u32).collect();
    // --from F: a long text's check file whose h′, h and log-softmax are
    // of its positions F on and its picks of every position. The positions before F are read as a prompt is (in pieces
    // of --batch, or one at a time), their picks held against the file's, their values not kept.
    let from = args.iter().position(|a| a == "--from").map_or(0, |i| args[i + 1].parse().expect("--from needs a position"));
    assert!(from < tokens, "--from {from} is not one of the check file's {tokens} positions");
    let window = tokens - from; // the positions whose values the file holds
    let inputs = 24 + 4 * tokens;
    let picks = inputs + 4 * window * layers * d;
    let mixed = picks + 2 * tokens * layers * used;
    let logp = mixed + 4 * window * layers * d;
    assert_eq!(file.len(), logp + 4 * window * vocab, "{} is not a qwen4exp model check file{}", check.display(), if from > 0 { format!(" whose values start at position {from}") } else { String::new() });
    // --ctx N: a context of N positions, for the experts that share the keys' buffers (`Qwen4::make_room`).
    let ctx = args.iter().position(|a| a == "--ctx").map_or(0, |i| args[i + 1].parse().expect("--ctx needs a number"));
    let mut m = open(args, warm, tokens.max(64).max(ctx), 1)?;
    assert!((m.layers, m.d, m.vocab, m.used, m.experts) == (layers, d, vocab, used, experts), "the check file is from another model");
    // --picture ROWS.bin: the check file's prompt holds a picture (lab/qwen4.py's pass of an
    // image prompt), whose rows stand where its tokens are, the first run of the picture's
    // token: `engine vision`'s OUT.bin (u32 nx, u32 ny, f32 [ny * nx][d]), or the lab's rows so.
    if let Some(i) = args.iter().position(|a| a == "--picture") {
        let file = std::fs::read(&args[i + 1])?;
        let [nx, ny] = [0, 4].map(|at| u32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize);
        let at = ids.iter().position(|&t| t == m.image_token).expect("the check file's tokens hold no picture");
        let run = ids[at..].iter().take_while(|&&t| t == m.image_token).count();
        assert!(file.len() == 8 + nx * ny * d * 4 && run == nx * ny, "{} holds {nx} x {ny} rows, and the check file's picture is {run} tokens", args[i + 1]);
        m.see(vec![Picture { at, nx, ny, rows: std::rc::Rc::new(gguf::f32s(&file[8..])) }]);
        println!("  a picture of {nx} x {ny} tokens at place {at}: its rows from {}", args[i + 1]);
    }
    let t0 = Instant::now();
    let first = args.iter().position(|a| a == "--steps").map_or(0, |i| args[i + 1].parse::<usize>().expect("--steps needs a number").min(tokens));
    assert!(from == 0 || first == 0, "--from and --steps do not go together");
    let (mut all, mut routed, mut entered, mut mixers) = (vec![], vec![], vec![], vec![]);
    // The positions before --from: their picks only.
    if from > 0 {
        m.batch(&ids[..from], false)?;
        routed.extend_from_slice(&m.routed);
    }
    m.record = true;
    // The written ones as a reply writes them (`write`: steps, or with --head passes whose
    // drafts stay where they are the file's tokens and are taken back where they are not).
    let mut at = 0;
    while at < first {
        m.write(ids[at], &mut |row, _| {
            all.extend_from_slice(row.logits);
            at += 1;
            (ids.get(at).copied().unwrap_or(0), at < first)
        })?;
        (routed.extend_from_slice(&m.routed), entered.extend_from_slice(&m.inputs), mixers.extend_from_slice(&m.mixed));
    }
    let [.., passes, made, kept] = m.turn;
    if passes > 0 {
        println!("  with the head: the {first} written tokens in {passes} passes; {made} drafts made, {kept} kept, the others taken back");
    }
    if first < tokens {
        all.extend(m.batch(&ids[first.max(from)..], true)?);
        (routed.extend_from_slice(&m.routed), entered.extend_from_slice(&m.inputs), mixers.extend_from_slice(&m.mixed));
    }
    (m.routed, m.inputs, m.mixed) = (routed, entered, mixers);
    let seconds = t0.elapsed().as_secs_f64();
    if m.gpu.reels {
        println!("  {} runs of the model went as commands recorded once (KEYHOLE_RAW_RUNS)", m.reels.played);
    }
    // --picks OUT.bin: the run's picks, as the check file has them (u16 [token][layer][used], best first), for a pass
    // of a lab reference that takes them: where the two pick otherwise at a near tie, the lab
    // then computes what the engine computed, and the values can be held against each other past it.
    if let Some(i) = args.iter().position(|a| a == "--picks") {
        std::fs::write(&args[i + 1], m.routed.iter().flat_map(|&e| (e as u16).to_le_bytes()).collect::<Vec<u8>>())?;
    }
    // --values OUT.bin: the run's h′ of the positions the file holds values of, f32 [position][layer][d] as the file's
    // block of them, to see where the two part.
    if let Some(i) = args.iter().position(|a| a == "--values") {
        std::fs::write(&args[i + 1], bytes(&m.inputs))?;
    }
    let (mut worst_in, mut worst_mixed, mut flips, mut first_flip, mut kl, mut same_top) = ((0f64, 0, 0), (0f64, 0, 0), 0, None, 0f64, 0);
    let mut parted = String::new(); // the experts the first differing pick has and has not
    for t in 0..tokens {
        for l in 0..layers {
            let at = t * layers + l;
            // How far apart, as the root of the mean square difference over the root of the mean square.
            let off = |want: &[f32], got: &[f32]| {
                let (o, s) = want.iter().zip(got).fold((0f64, 0f64), |(o, s), (w, g)| (o + ((w - g) as f64).powi(2), s + (*w as f64).powi(2)));
                (o / s).sqrt()
            };
            // Once the engine and the reference pick different experts they compute different things.
            if first_flip.is_none() && t >= from {
                let kept = (t - from) * layers + l; // the place of the position's values, in the file and in the run's record
                let e = off(&gguf::f32s(&file[inputs + 4 * kept * d..][..4 * d]), &m.inputs[kept * d..][..d]);
                if e > worst_in.0 {
                    worst_in = (e, t, l);
                }
                let e = off(&gguf::f32s(&file[mixed + 4 * kept * d..][..4 * d]), &m.mixed[kept * d..][..d]);
                if e > worst_mixed.0 {
                    worst_mixed = (e, t, l);
                }
            }
            let mut want: Vec<u32> = file[picks + 2 * at * used..][..2 * used].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32).collect();
            let mut got = m.routed[at * used..][..used].to_vec();
            (want.sort(), got.sort());
            if want != got {
                flips += 1;
                if first_flip.is_none() {
                    parted = format!(": the lab's {:?}, the engine's {:?}", want.iter().filter(|e| !got.contains(e)).collect::<Vec<_>>(), got.iter().filter(|e| !want.contains(e)).collect::<Vec<_>>());
                }
                first_flip.get_or_insert((t, l));
            }
        }
        if t < from {
            continue;
        }
        let logits = &all[(t - from) * vocab..][..vocab];
        let want = gguf::f32s(&file[logp + 4 * (t - from) * vocab..][..4 * vocab]);
        let top = logits.iter().cloned().fold(f32::MIN, f32::max) as f64;
        let norm = top + logits.iter().map(|&l| (l as f64 - top).exp()).sum::<f64>().ln();
        kl += want.iter().zip(logits).map(|(&w, &l)| (w as f64).exp() * (w as f64 - (l as f64 - norm))).sum::<f64>();
        same_top += (most_likely(&want) == most_likely(logits)) as usize;
    }
    // Equal hashes: the same numbers to the bit (FNV-1a over the bits of every logit and h′ the file holds).
    let hash = all.iter().chain(&m.inputs).fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3));
    let how = if m.batch_max == 1 { "one token at a time".to_string() } else { format!("in batches of up to {}", m.batch_max) };
    let values = if from > 0 { format!(" (its values at positions {from} to {}, its picks at every position)", tokens - 1) } else { String::new() };
    println!("{tokens} tokens against the lab's reference{values}, {how}, in {seconds:.1} s:");
    println!("  h' (the experts' input) off by at most {:.1e} of its size (token {}, layer {}), while both pick the same experts", worst_in.0, worst_in.1, worst_in.2);
    println!("  h (the token mixer's input) off by at most {:.1e} of its size (token {}, layer {})", worst_mixed.0, worst_mixed.1, worst_mixed.2);
    match first_flip {
        None => println!("  routing: all {} picks of {used} experts are the same", tokens * layers),
        Some((t, l)) => println!("  routing: {flips} of {} picks differ, the first at token {t}, layer {l}{parted}", tokens * layers),
    }
    println!("  next token: KL from the reference {:.1e} on average, same top token at {same_top} of {window} positions", kl / window as f64);
    println!("  logits and h' hash to {hash:016x}");
    report("  the run", &m.stats, seconds);
    if let Some(line) = m.kvram_report() {
        println!("{line}");
    }
    Ok(())
}

/// The head alone against the lab's reference of it, as `verify` holds the model against its
/// own (docs/qwen4-mtp.md section 11). CHECK.bin (`python lab/qwen4_mtp.py check`): eight u32
/// (rows, steps, streams, width, vocabulary, tokens kept, experts used, the first written
/// row); the rows' tokens; for every row the model's residual the head reads there (f32,
/// [4][width]) and the model's two most likely tokens with their log-probabilities; then for
/// each step of the chains that start at every row, a block a row each: the head's most likely
/// tokens, best first (u32), their log-probabilities, its first mixer's output h, its picks
/// (u16), its MoE's input h′, its residual. The engine runs every row's chain on the file's
/// inputs, each step on its own draft, the cache filling as the rows pass (a row's first step
/// is its entry); a chain is compared while both drafted the same tokens. Then the cache is
/// filled once more in runs of --batch (8), as a prompt fills it, and must hold the same bits.
/// --out FILE writes the engine's values in the file's layout, for
/// `python lab/qwen4_mtp_check.py compare CHECK.bin FILE`.
fn mtp(args: &[String], warm: &Path, head: &Path, check: &Path) -> io::Result<()> {
    let file = std::fs::read(check)?;
    let word = |i: usize| u32::from_le_bytes(file[4 * i..][..4].try_into().unwrap()) as usize;
    let [rows, steps, streams, d, vocab, kept, used, _] = [0, 1, 2, 3, 4, 5, 6, 7].map(word);
    let sizes = [4 * kept, 4 * kept, 4 * d, 2 * used, 4 * d, 4 * streams * d]; // bytes a row of a step's blocks
    let (residual, first) = (32 + 4 * rows, 32 + rows * (4 + sizes[5] + 16));
    assert_eq!(file.len(), first + rows * steps * sizes.iter().sum::<usize>(), "{} is not a check file of the head", check.display());
    // Where row q of block `which` of step s is.
    let cell = |s: usize, which: usize, q: usize| {
        let at = first + rows * (s * sizes.iter().sum::<usize>() + sizes[..which].iter().sum::<usize>()) + q * sizes[which];
        at..at + sizes[which]
    };
    let with: Vec<String> = args.iter().cloned().chain(["--head", &head.to_string_lossy(), "--draft", "0"].map(String::from)).collect();
    let mut m = open(&with, warm, (rows + steps).max(64), 8)?;
    // The head keeps four streams.
    assert!((m.d, m.vocab, m.used) == (d, vocab, used) && streams == 4, "the check file is from another model");
    let tokens: Vec<u32> = (0..rows).map(|q| word(8 + q) as u32).collect();
    let (last, x, state) = m.head.as_ref().map(|h| (h.last.clone(), h.x.clone(), h.state.clone())).unwrap();
    let probe = m.gpu.staging(((6 * d + 3 * used) * 4) as u64); // h, the picks, h′, the residual
    let mut ours = file.clone();
    let mut gpu_ten = 0; // draft steps whose ten most likely the GPU found as the CPU finds them (k::TOP10)
    let t0 = Instant::now();
    for q in 0..rows {
        m.gpu.queue.write_buffer(&last, 0, &file[residual + q * sizes[5]..][..sizes[5]]);
        let mut token = tokens[q];
        for s in 0..steps {
            let mut enc = m.gpu.device.create_command_encoder(&Default::default());
            let taken = |enc: &mut wgpu::CommandEncoder, at: u64, from: &Buffer, words: usize| enc.copy_buffer_to_buffer(from, 0, &probe, at, words as u64 * 4);
            m.head_run(q + s, &[token], (s == 0) as usize, true, None, 0);
            // The logits themselves: with the GPU's ten (`Head::top`) a draft step hands back those alone.
            enc.copy_buffer_to_buffer(&m.logits_buffer, 0, &m.logits_staging, 0, vocab as u64 * 4);
            [(0, &m.h, d), (4 * d, &m.picked, 3 * used), (4 * d + 12 * used, &m.hm, d), (8 * d + 12 * used, &x, 4 * d)].iter().for_each(|&(at, from, words)| taken(&mut enc, at as u64, from, words));
            m.gpu.submit([enc.finish()]);
            let (mut logits, mut back) = (vec![], vec![]);
            m.gpu.read(&[&m.logits_staging, &probe], |i, bytes| match i {
                0 => logits = gguf::f32s(&bytes[..vocab * 4]),
                _ => back = bytes.to_vec(),
            });
            // The most likely tokens, best first, and their log-probabilities over the vocabulary.
            let top = logits.iter().cloned().fold(f32::MIN, f32::max) as f64;
            let norm = top + logits.iter().map(|&l| (l as f64 - top).exp()).sum::<f64>().ln();
            let order = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
            let mut best: Vec<u32> = (0..vocab as u32).collect();
            best.select_nth_unstable_by(kept - 1, order);
            best.truncate(kept);
            best.sort_by(order);
            if let Some((top, staging)) = m.head.as_ref().and_then(|h| h.top.as_ref()) {
                let mut enc = m.gpu.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(top, 0, staging, 0, 80);
                m.gpu.submit([enc.finish()]);
                m.gpu.read(&[staging], |_, bytes| {
                    let word = |i: usize| u32::from_le_bytes(bytes[4 * i..][..4].try_into().unwrap());
                    gpu_ten += (0..10).all(|k| word(k) == best[k] && word(10 + k) == logits[best[k] as usize].to_bits()) as usize;
                });
            }
            token = best[0];
            let picks = back[4 * d..][..4 * used].chunks_exact(4).flat_map(|e| [e[0], e[1]]);
            ours.splice(cell(s, 0, q), best.iter().flat_map(|t| t.to_le_bytes()));
            ours.splice(cell(s, 1, q), best.iter().flat_map(|&t| ((logits[t as usize] as f64 - norm) as f32).to_le_bytes()));
            ours.splice(cell(s, 2, q), back[..4 * d].iter().copied());
            ours.splice(cell(s, 3, q), picks);
            ours.splice(cell(s, 4, q), back[4 * d + 12 * used..][..4 * d].iter().copied());
            ours.splice(cell(s, 5, q), back[8 * d + 12 * used..][..sizes[5]].iter().copied());
        }
    }
    let seconds = t0.elapsed().as_secs_f64();
    println!("{rows} rows of {steps} steps against the lab's reference of the head, in {seconds:.1} s:");
    if m.head.as_ref().is_some_and(|h| h.top.is_some()) {
        println!("  the ten most likely as the GPU finds them for a draft step: the CPU's tokens and logits, in order, at {gpu_ten} of {} steps", rows * steps);
    }
    let words = |bytes: &[u8]| bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<u32>>();
    let sorted = |mut v: Vec<u32>| {
        v.sort();
        v
    };
    // How far apart, as the root of the mean square difference over the root of the mean square.
    let off = |want: &[u8], got: &[u8]| {
        let (o, s) = gguf::f32s(want).iter().zip(gguf::f32s(got)).fold((0f64, 0f64), |(o, s), (w, g)| (o + ((w - g) as f64).powi(2), s + (*w as f64).powi(2)));
        (o / s).sqrt()
    };
    let mut alive = vec![true; rows];
    for s in 0..steps {
        let chains: Vec<usize> = (0..rows).filter(|&q| alive[q]).collect();
        let (mut same, mut worst, mut far, mut parted) = ([0; 4], 0f32, [0f64; 3], vec![]); // the same draft, ten in order, ten, experts
        for &q in &chains {
            let (want, got) = (words(&file[cell(s, 0, q)]), words(&ours[cell(s, 0, q)]));
            let (logp, ours_logp) = (gguf::f32s(&file[cell(s, 1, q)]), gguf::f32s(&ours[cell(s, 1, q)]));
            let picks = |from: &[u8]| sorted(from[cell(s, 3, q)].chunks_exact(2).map(|e| u16::from_le_bytes([e[0], e[1]]) as u32).collect());
            let experts = picks(&file) == picks(&ours);
            for (count, yes) in same.iter_mut().zip([want[0] == got[0], want == got, sorted(want.clone()) == sorted(got.clone()), experts]) {
                *count += yes as usize;
            }
            worst = (0..kept).filter(|&i| want[i] == got[i]).fold(worst, |w, i| w.max((logp[i] - ours_logp[i]).abs()));
            // Once the engine and the reference pick different experts they compute different things.
            for (far, which) in far.iter_mut().zip([2, 4, 5]).filter(|_| experts) {
                *far = far.max(off(&file[cell(s, which, q)], &ours[cell(s, which, q)]));
            }
            if want[0] != got[0] {
                parted.push(format!("    row {q}: the reference drafts {} and the engine {}; the reference's first two are {:.1e} nats apart, the engine's {:.1e}", want[0], got[0], logp[0] - logp[1], ours_logp[0] - ours_logp[1]));
                alive[q] = false; // a later step reads this draft
            }
        }
        println!("  step {} ({} chains): the same draft at {}, the same {kept} tokens in order at {} (as sets {}), their log-probabilities off by at most {worst:.1e}; the same experts at {}", s + 1, chains.len(), same[0], same[1], same[2], same[3]);
        println!("    while the experts are the same, off by at most: h (the first mixer's output) {:.1e}, h' (the experts' input) {:.1e}, the residual {:.1e} of its size", far[0], far[1], far[2]);
        parted.iter().take(5).for_each(|line| println!("{line}"));
    }
    // The cache the chains left (each position's entry is its row's first step), and the same
    // filled in runs, as a prompt fills it: equal hashes, the same bits.
    let cache = |m: &Qwen4| {
        // Keys, values, raw keys, the complete blocks' pooled keys.
        let sizes = [rows * 512, rows * 512, rows * 128, rows / 4 * 128].map(|floats| floats as u64 * 4);
        let staging = m.gpu.staging(sizes.iter().sum());
        let mut enc = m.gpu.device.create_command_encoder(&Default::default());
        state.iter().zip(sizes).filter(|&(_, size)| size > 0).fold(0, |at, (from, size)| {
            enc.copy_buffer_to_buffer(from, 0, &staging, at, size);
            at + size
        });
        m.gpu.submit([enc.finish()]);
        let mut hash = 0;
        m.gpu.read(&[&staging], |_, bytes| hash = fnv(words(bytes).into_iter()));
        hash
    };
    let stepped = cache(&m);
    let mut enc = m.gpu.device.create_command_encoder(&Default::default());
    state.iter().for_each(|buffer| enc.clear_buffer(buffer, 0, None));
    m.gpu.submit([enc.finish()]);
    let cleared = cache(&m);
    let run = m.batch_max;
    for from in (0..rows).step_by(run) {
        // The run's residuals: its first position's in `last`, the others' a row behind in x.
        let count = run.min(rows - from);
        m.gpu.queue.write_buffer(&last, 0, &file[residual + from * sizes[5]..][..sizes[5]]);
        if count > 1 {
            m.gpu.queue.write_buffer(&x, 0, &file[residual + (from + 1) * sizes[5]..][..(count - 1) * sizes[5]]);
        }
        m.head_run(from, &tokens[from..from + count], 1, false, None, 0);
    }
    let batched = cache(&m);
    println!("  the head's cache of {rows} positions hashes to {stepped:016x} filled by the chains, to {batched:016x} filled in runs of {run} ({cleared:016x} emptied between): {}", if stepped == batched && stepped != cleared { "the same bits" } else { "NOT the same" });
    if let Some(i) = args.iter().position(|a| a == "--out") {
        std::fs::write(&args[i + 1], &ours)?;
    }
    Ok(())
}

/// KL(p ‖ q) and whether the most likely token is the same, from two sets of logits.
fn kl(p: &[f32], q: &[f32]) -> (f64, bool) {
    let logp = |l: &[f32]| -> Vec<f64> {
        let top = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
        let norm = top + l.iter().map(|&v| (v as f64 - top).exp()).sum::<f64>().ln();
        l.iter().map(|&v| v as f64 - norm).collect()
    };
    let kl = logp(p).iter().zip(logp(q)).map(|(a, b)| a.exp() * (a - b)).sum();
    (kl, most_likely(p) == most_likely(q))
}

/// The model on a prompt's tokens (u32 each) against llama.cpp's logits at every position, from
/// llama-results files (a GGUF with "tokens" and "logits", f32 [position][vocabulary]); the
/// first file is also held against the others, for the scale of llama.cpp's own differences.
fn against(args: &[String], warm: &Path, tokens: &Path, files: &[String]) -> io::Result<()> {
    let ids: Vec<u32> = std::fs::read(tokens)?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let mut m = open(args, warm, ids.len().max(64), 1)?;
    let mut theirs = vec![];
    for path in files {
        let at = gguf::read(Path::new(path))?.tensors.get("logits").expect("a llama-results file has logits").offset as usize;
        theirs.push(gguf::f32s(&std::fs::read(path)?[at..][..ids.len() * m.vocab * 4]));
    }
    let (mut ours, mut among) = (vec![(0f64, 0usize); files.len()], vec![(0f64, 0usize); files.len()]);
    let t0 = Instant::now();
    let all = m.batch(&ids, true)?;
    for t in 0..ids.len() {
        let logits = &all[t * m.vocab..][..m.vocab];
        let row = |f: usize| &theirs[f][t * m.vocab..][..m.vocab];
        let mut line = format!("position {t:3}: ours {:6}", most_likely(logits));
        for f in 0..files.len() {
            let (k, same) = kl(row(f), logits);
            ours[f] = (ours[f].0 + k, ours[f].1 + same as usize);
            let (k0, same0) = kl(row(0), row(f));
            among[f] = (among[f].0 + k0, among[f].1 + same0 as usize);
            line += &format!(", file {f} {:6} KL {k:.1e}", most_likely(row(f)));
        }
        println!("{line}");
    }
    let n = ids.len();
    println!("{n} positions in {:.1} s", t0.elapsed().as_secs_f64());
    for (f, path) in files.iter().enumerate() {
        println!("  against {path}: KL {:.2e} on average, same top token at {} of {n}; file 0 against it: KL {:.2e}, {} of {n}", ours[f].0 / n as f64, ours[f].1, among[f].0 / n as f64, among[f].1);
    }
    Ok(())
}

/// The context going back, held against a fresh read (`engine back`; the gate of `rewind`). The
/// prompt's tokens (u32 each) are read as a server reads them, a call a piece of --batch (1024),
/// and `tokens` are written after them, always the most likely one. Then comes a prompt that
/// differs from what the context holds at token --at D (the same prompt with another token
/// there; D: an eighth of the prompt before its end): the context goes back to the latest
/// checkpoint at or before D, the rest is read and `tokens` are written. Last the context is
/// forgotten and the second prompt is read from zero, as every prompt that differed was before
/// there were checkpoints, and the same tokens are written. Says what a checkpoint takes and
/// costs, the seconds of each read, and whether the second prompt's reply has the same logits
/// either way (those its last token gives and those after each written token): the same bits
/// with --still and a hot set that --vram-gb pins, as the pieces after going back are cut
/// where the fresh read cuts them (a checkpoint is at the end of a piece, and the two prompts
/// are of one length), unless a piece goes through the scratch (`long_experts`: 512 positions
/// or more), whose sums are added in an order that follows what RAM holds. For such runs it
/// holds the picks of the positions read again against the fresh read's, and, as a control
/// that no checkpoint has a part in, the picks of the first read against the last on the
/// tokens the two prompts share: two reads from zero with other experts in RAM.
fn back(args: &[String], warm: &Path, prompt: &Path, tokens: usize, ctx: usize) -> io::Result<()> {
    let first: Vec<u32> = std::fs::read(prompt)?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    assert!(first.len() >= 2, "the prompt is shorter than two tokens");
    let at = args.iter().position(|a| a == "--at").map_or(first.len() - (first.len() / 8).max(1), |i| args[i + 1].parse().expect("--at needs a position"));
    let d = at.min(first.len() - 1);
    let mut second = first.clone();
    second[d] ^= 1;
    let mut m = open(args, warm, ctx.max(first.len() + tokens), 1024)?;
    assert!((second[d] as usize) < m.vocab, "token {} has no neighbour in the vocabulary: another --at", first[d]);
    // A prompt and its reply: the seconds of the read, the tokens written (`follow`'s, if
    // given), the logits each was chosen from, then those after the last, and the picks of
    // the prompt's positions.
    let reply = |m: &mut Qwen4, prompt: &[u32], follow: Option<&[u32]>| -> io::Result<(f64, Vec<u32>, Vec<f32>, Vec<u32>)> {
        let (t0, mut logits, mut picks) = (Instant::now(), vec![], vec![]);
        for piece in prompt.chunks(m.batch_max) {
            logits = m.batch(piece, false)?;
            picks.extend_from_slice(&m.routed);
        }
        let seconds = t0.elapsed().as_secs_f64();
        let pick = |logits: &[f32], n: usize| follow.map_or_else(|| most_likely(logits), |f| f.get(n).copied().unwrap_or(0));
        let (mut written, mut next, mut all) = (vec![], pick(&logits, 0), logits);
        while written.len() < tokens {
            m.write(next, &mut |row, _| {
                written.push(next);
                all.extend_from_slice(row.logits);
                next = pick(row.logits, written.len());
                (next, written.len() < tokens)
            })?;
        }
        Ok((seconds, written, all, picks))
    };
    // A checkpoint where the sequence is, waited for: its milliseconds, whether its memory was
    // new, and the bytes of VRAM in use that it added.
    let keep = |m: &mut Qwen4| {
        m.gpu.wait();
        let (t0, new, vram) = (Instant::now(), m.spare.is_empty() && m.checkpoints.len() < CHECKPOINTS, m.gpu.vram());
        m.keep(0);
        m.gpu.wait();
        (1e3 * t0.elapsed().as_secs_f64(), new, vram.zip(m.gpu.vram()).map_or(0, |(before, after)| after.1 as i64 - before.1 as i64))
    };
    // With --trials N the whole of it again N - 1 times in this process, from a reset, each
    // held against the first: a fault that comes once in many runs shows in one load. Each
    // read's layers are then marked as the CPU's part saw them (`Qwen4::marks`), so that a
    // trial that parts says where.
    let trials = args.iter().position(|a| a == "--trials").map_or(1, |i| args[i + 1].parse::<usize>().expect("--trials needs a count"));
    if trials > 1 {
        m.marks = Some(vec![]);
        let (buffer, at) = m.gpu.host((m.layers * m.short * m.d * 4) as u64, true);
        m.seen = Some((buffer, at));
    }
    let marked = |m: &mut Qwen4| m.marks.as_mut().map(std::mem::take).unwrap_or_default();
    let m_short = m.short;
    let (first_s, first_written, first_logits, first_picks) = reply(&mut m, &first, None)?;
    let first_marks = marked(&mut m);
    let (held, (keep_ms, new, vram)) = (m.pos, keep(&mut m));
    let t0 = Instant::now();
    let same = m.rewind(d);
    m.gpu.wait();
    let back_ms = 1e3 * t0.elapsed().as_secs_f64();
    let (after_s, written, after, after_picks) = reply(&mut m, &second[same..], None)?;
    let after_marks = marked(&mut m);
    let (again_ms, again_new, _) = keep(&mut m);
    let (bytes, kept) = (m.carried(0).map(|(_, one, _, _)| one).sum::<u64>(), m.checkpoints.iter().map(|c| c.pos).collect::<Vec<usize>>());
    m.reset();
    let (before_s, _, before, before_picks) = reply(&mut m, &second, Some(&written))?;
    let marks = [first_marks, after_marks, marked(&mut m)];
    // Where a trial's read parts from the first trial's: the run's position and the layer, and
    // whether what the GPU handed the CPU differs there or only the CPU's sum.
    let parted = |what: &str, ours: &[Mark], first: &[Mark]| {
        // The GPU's copy of a layer's CPU sum after its join against the sum the CPU wrote: the
        // marks of a run are by layer, then position, so a position's layer before is a run's
        // positions back.
        let mut stale = vec![];
        for (i, m) in ours.iter().enumerate().filter(|(_, m)| m.layer > 0) {
            let before = ours[..i].iter().rev().find(|b| b.pos == m.pos && b.layer + 1 == m.layer);
            if before.is_some_and(|b| b.sum != m.seen) {
                stale.push(format!("{} {}", m.pos, m.layer - 1));
            }
        }
        let stale = if stale.is_empty() { String::new() } else { format!("; in {what} the GPU's copy of the CPU's sum after the join was not the sum written at {} (position layer: {})", stale.len(), stale.iter().take(6).cloned().collect::<Vec<_>>().join(", ")) };
        let moved = ours.iter().filter(|m| m.moved).count();
        let moved = if moved > 0 { format!("; in {what} the hand-over changed while the CPU used it at {moved} layers of positions") } else { String::new() };
        let same = |a: &Mark, b: &Mark| (a.pos, a.layer, a.h, a.picks, a.sum) == (b.pos, b.layer, b.h, b.picks, b.sum);
        let at = match ours.iter().zip(first).position(|(a, b)| !same(a, b)) {
            Some(i) => {
                let (a, b) = (&ours[i], &first[i]);
                // The positions of that layer of the run that part there, and how.
                let run: Vec<String> = ours.iter().zip(first).filter(|(o, f)| o.layer == a.layer && o.pos.abs_diff(a.pos) < m_short && !same(o, f)).map(|(o, f)| format!("{}{}{}{}", o.pos, if o.h != f.h { " h" } else { "" }, if o.picks != f.picks { " picks" } else { "" }, if o.sum != f.sum { " sum" } else { "" })).collect();
                let how = if a.h != b.h || a.picks != b.picks { "the GPU's hand-over differs" } else { "the CPU's sum differs, the GPU's hand-over is the same" };
                format!("; {what} parts at position {}, layer {}: {how} (there: {})", a.pos, a.layer, run.join(", "))
            }
            None if ours.len() != first.len() => format!("; {what} has {} marks for {}", ours.len(), first.len()),
            None => String::new(),
        };
        at + &moved + &stale
    };
    let vocab = m.vocab;
    let same_bits = |a: &[f32], b: &[f32]| a.chunks_exact(vocab).zip(b.chunks_exact(vocab)).filter(|(a, b)| a.iter().zip(b.iter()).all(|(a, b)| a.to_bits() == b.to_bits())).count();
    let hashes = [fnv_f(&first_logits), fnv_f(&after), fnv_f(&before)];
    let mut alike = 0;
    for trial in 2..=trials {
        m.reset();
        let (s0, w0, l0, _) = reply(&mut m, &first, None)?;
        let m0 = marked(&mut m);
        keep(&mut m);
        let at = m.rewind(d);
        m.gpu.wait();
        let (s1, w1, l1, _) = reply(&mut m, &second[at..], None)?;
        let m1 = marked(&mut m);
        keep(&mut m);
        m.reset();
        let (s2, _, l2, _) = reply(&mut m, &second, Some(&w1))?;
        let m2 = marked(&mut m);
        let now = [fnv_f(&l0), fnv_f(&l1), fnv_f(&l2)];
        let fine = now == hashes && w0 == first_written && w1 == written && at == same && same_bits(&l1, &l2) == tokens + 1;
        alike += fine as usize;
        let stale = std::mem::take(&mut m.stale);
        let wheres = [("the first read", &m0, &marks[0]), ("the read after going back", &m1, &marks[1]), ("the read from zero", &m2, &marks[2])].map(|(what, ours, first)| parted(what, ours, first)).concat();
        println!("trial {trial}: the same bits at {} of {} rows; the first prompt's reply {:016x}, after going back {:016x}, from zero {:016x}; reads of {s0:.2}, {s1:.2} and {s2:.2} s{}{wheres}", same_bits(&l1, &l2), tokens + 1, now[0], now[1], now[2], if fine { "" } else { ": NOT as the first trial" });
        for line in stale {
            println!("  the GPU had a CPU sum otherwise than written after its join: {line}");
        }
    }
    if trials > 1 {
        println!("trials: {alike} of {} as the first", trials - 1);
    }

    println!("a checkpoint: {bytes} bytes of RAM, {:.1} experts' worth; at most {CHECKPOINTS}, one where a batch ends and one every {EVERY} written positions", bytes as f64 / m.store.expert_bytes() as f64);
    let memory = |new: bool| if new { ", its memory allocated" } else { "" };
    println!("  keeping one: {keep_ms:.1} ms{} ({vram} bytes more of VRAM in use after it), and {again_ms:.1} ms{}; going back to one: {back_ms:.1} ms (each waited for; the engine does not wait)", memory(new), memory(again_new));
    let speed = |n: usize, s: f64| format!("{n} tokens read in {s:.2} s = {:.1} tok/s", n as f64 / s);
    println!("the prompt, from zero: {}", speed(first.len(), first_s));
    println!("a prompt that differs at token {d} of the {held} held: back to {same}, {}; checkpoints then at {kept:?}", speed(second.len() - same, after_s));
    println!("the same prompt from zero, as before: {}", speed(second.len(), before_s));
    // The picks of the positions read after going back, each layer's as a set, against the fresh read's.
    let set = |picks: &[u32]| {
        let mut picks = picks.to_vec();
        picks.sort();
        picks
    };
    let row = m.layers * m.used;
    let picks = |what: &str, from: usize, a: &[u32], b: &[u32]| {
        let parted: Vec<usize> = a.chunks(m.used).zip(b.chunks(m.used)).enumerate().filter(|(_, (a, b))| set(a) != set(b)).map(|(i, _)| i).collect();
        match parted.first() {
            None => println!("the picks of {what}: all {} the same", a.len() / m.used),
            Some(i) => println!("the picks of {what}: {} of {} differ, the first at position {}, layer {}", parted.len(), a.len() / m.used, from + i / m.layers, i % m.layers),
        }
    };
    picks(&format!("the {} positions read after going back, against those from zero", second.len() - same), same, &after_picks, &before_picks[same * row..]);
    // The control: two reads from zero of the tokens the two prompts share, the first with RAM as it was loaded.
    picks(&format!("the {d} positions the two prompts share, the first read from zero against the last"), 0, &first_picks[..d * row], &before_picks[..d * row]);
    let rows = tokens + 1;
    let (mut bits, mut top, mut sum, mut worst) = (vec![], 0, 0.0, 0f64);
    for (a, b) in after.chunks_exact(m.vocab).zip(before.chunks_exact(m.vocab)) {
        let (k, alike) = kl(b, a);
        bits.push(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
        (top, sum, worst) = (top + alike as usize, sum + k, worst.max(k));
    }
    let (equal, prompts) = (bits.iter().filter(|&&same| same).count(), if bits[0] { "among them" } else { "not among them" });
    println!("its reply's logits after going back, against those from zero: the same bits at {equal} of {rows} rows (the row the prompt gives {prompts}), the same most likely token at {top}, KL {:.1e} on average and {worst:.1e} at most", sum / rows as f64);
    println!("  after going back they hash to {:016x}", fnv_f(&after));
    if let Some(line) = m.kvram_report() {
        println!("{line}");
    }
    // Which read parted, if two did: the first prompt's reply (whose state the checkpoint
    // holds) and the read from zero, beside the read after going back.
    println!("  the first prompt's reply hashes to {:016x}, the second's from zero to {:016x}", hashes[0], hashes[2]);
    Ok(())
}

/// A run that `generate` kept (--save) and another follows (--follow): the prompt, the tokens
/// written, and the logits each was chosen from. In the file: three u32 (prompt length, tokens
/// written, vocabulary), the prompt, the tokens written, then the logits [written][vocabulary] f32.
/// A file that ends after the tokens written is a text to write and no run's (made by hand, say
/// to have a reply copy its own context as a session's calls do): it is followed, and compared
/// with nothing.
struct Saved {
    prompt: Vec<u32>,
    written: Vec<u32>,
    logits: Vec<f32>,
}

impl Saved {
    fn read(path: &Path) -> io::Result<Saved> {
        let bytes = std::fs::read(path)?;
        let words: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let (p, w, v) = (words[0] as usize, words[1] as usize, words[2] as usize);
        assert!(words.len() == 3 + p + w + w * v || words.len() == 3 + p + w, "{} is not a saved run", path.display());
        let (prompt, written) = (words[3..3 + p].to_vec(), words[3 + p..3 + p + w].to_vec());
        Ok(Saved { prompt, written, logits: words[3 + p + w..].iter().map(|&b| f32::from_bits(b)).collect() })
    }

    fn write(&self, path: &Path, vocab: usize) -> io::Result<()> {
        let head = [self.prompt.len(), self.written.len(), vocab].map(|n| n as u32);
        let words = head.iter().chain(&self.prompt).chain(&self.written).copied().chain(self.logits.iter().map(|v| v.to_bits()));
        std::fs::write(path, words.flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())
    }
}

/// Reads the prompt's tokens (u32 each) in batches (--batch), then writes `tokens` more one at
/// a time, the most likely one, or with --temperature T, --top-p P, --top-k K a draw of the
/// server's sampler (sampling.rs) from a generator seeded with --seed S (1): one number a
/// written token, in order, with the head or without it. Prints the text and where the time
/// went. With `learn`,
/// writes the routing of every token (tiers::Trace), to start a later run's tiers from. With
/// --save FILE, keeps the run (`Saved`); with --follow FILE, writes the tokens a kept run wrote
/// instead of its own, and says how far its logits are from that run's at each of them but the
/// first (which the prompt gives): the share of the same most likely token, and the mean KL.
/// KEYHOLE_DUMP_ATTN=DIR (a measurement's tool, `kbench attn`): after a read, the last sparse-attention layer's
/// rows of the read's last piece as they are left (the queries, the gates, the output and the indexer's choice,
/// each buffer whole) and that layer's keys and values up to position `end`, each a file of DIR, and `meta.txt`:
/// the piece's first position and its positions (`count`, if the read's last piece was its last call's).
fn dump_attention(m: &Qwen4, dir: &Path, end: usize, count: usize) -> io::Result<()> {
    std::fs::create_dir_all(dir)?;
    m.gpu.wait();
    let pieces = end.min(count);
    let mut piece = pieces;
    while piece > MAX {
        piece -= MAX;
    }
    // The buffers of the layer whose values at the piece's first position are those of qkv's row 0 (the order of
    // `filed` is that of the experts' homes, not the layers').
    let bytes_at = |buffer: &Buffer, from: u64, n: u64| {
        let stage = m.gpu.staging(n);
        let mut enc = m.gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buffer, from, &stage, 0, n);
        m.gpu.submit([enc.finish()]);
        let mut out = vec![];
        m.gpu.read(&[&stage], |_, b| out = b.to_vec());
        out
    };
    let qkv_row = m.attn_rows[1].size() / 4 / m.batch_max as u64;
    let kv_floats = (m.key_bytes / 4) as u64;
    let want = bytes_at(&m.attn_rows[1], (qkv_row - kv_floats) * 4, kv_floats * 4);
    let matching: Vec<usize> = (0..m.filed.len() / 2).filter(|&a| bytes_at(&m.filed[2 * a + 1], ((end - piece) * m.key_bytes) as u64, kv_floats * 4) == want).collect();
    println!("the buffers whose values at {} are qkv's: {matching:?} of {}", end - piece, m.filed.len() / 2);
    let keys = 2 * matching.first().copied().unwrap_or(m.filed.len() / 2 - 1);
    // Every layer's values from 2,048 positions before the piece to its end, to find which is which.
    for a in 0..m.filed.len() / 2 {
        let from = (end - piece).saturating_sub(2048);
        let rows = bytes_at(&m.filed[2 * a + 1], (from * m.key_bytes) as u64, ((end - from) * m.key_bytes) as u64);
        std::fs::write(dir.join(format!("values-{a}-from-{from}.bin")), rows)?;
    }
    let parts: Vec<(&str, &Buffer, u64)> = vec![
        ("q.bin", &m.attn_rows[0], m.attn_rows[0].size()),
        ("qkv.bin", &m.attn_rows[1], m.attn_rows[1].size()),
        ("att.bin", &m.attn_rows[2], m.attn_rows[2].size()),
        ("chosen.bin", &m.attn_rows[3], m.attn_rows[3].size()),
        ("keys.bin", &m.filed[keys], (end * m.key_bytes) as u64),
        ("values.bin", &m.filed[keys + 1], (end * m.key_bytes) as u64),
    ];
    const CHUNK: u64 = 64 << 20;
    let stage = m.gpu.staging(CHUNK);
    for (name, buffer, bytes) in parts {
        let mut out = std::io::BufWriter::new(std::fs::File::create(dir.join(name))?);
        let mut done = 0;
        while done < bytes {
            let n = (bytes - done).min(CHUNK);
            let mut enc = m.gpu.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(buffer, done, &stage, 0, n);
            m.gpu.submit([enc.finish()]);
            m.gpu.read(&[&stage], |_, b| out.write_all(&b[..n as usize]).expect("writing the dump"));
            done += n;
        }
    }
    std::fs::write(dir.join("meta.txt"), format!("pos {}\ncount {piece}\nend {end}\nkey_bytes {}\n", end - piece, m.key_bytes))?;
    println!("the last sparse-attention layer's rows of the last piece ({piece} positions from {}) and its keys and values up to {end} written to {}", end - piece, dir.display());
    Ok(())
}

fn generate(args: &[String], warm: &Path, prompt: &Path, tokens: usize, ctx: usize, learn: Option<&Path>) -> io::Result<()> {
    let prompt: Vec<u32> = std::fs::read(prompt)?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    assert!(!prompt.is_empty(), "the prompt is empty");
    let file = |name: &str| args.iter().position(|a| a == name).map(|i| Path::new(&args[i + 1]).to_path_buf());
    let follow = file("--follow").map(|p| Saved::read(&p)).transpose()?;
    let tokens = follow.as_ref().map_or(tokens, |f| f.written.len());
    assert!(follow.as_ref().map_or(true, |f| f.prompt == prompt), "the kept run read another prompt");
    let keep = follow.as_ref().is_some_and(|f| !f.logits.is_empty()) || file("--save").is_some(); // every token's logits
    let number = |name: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].parse::<f64>().unwrap_or_else(|_| panic!("{name} needs a number")));
    let mut sampler = crate::sampling::Sampler::new(number("--temperature"), number("--top-p"), number("--top-k").map(|k| k as usize), number("--seed").map_or(1, |s| s as u64));
    let mut m = open_budget(args, warm, ctx.max(prompt.len() + tokens), prompt.len().min(MAX), None)?; // room for the prompt in one batch
    m.sampled = (!sampler.greedy()).then_some(false); // the head's floor where the tokens are drawn (`floor`): not a call
    if keep {
        m.few = None; // every token's logits whole (few.rs): they are compared or saved
    }
    if !sampler.greedy() {
        let floor = if m.draft > 0 { format!("; the head drafts while its confidence stays at {} or above", m.floor(0)) } else { String::new() };
        println!("  each written token drawn: {}{floor}", ["--temperature", "--top-p", "--top-k", "--seed"].map(|f| format!("{f} {}", number(f).map_or("-".into(), |v| v.to_string()))).join(" "));
    }
    // RAM's other experts (`ram_fill`), waited for: a server reads them behind its load while nobody asks, and the
    // prompt's time here is then a read's with them there, not a process's first seconds.
    let (filling, filled) = (Instant::now(), m.ram_fill()?);
    if filled > 0 {
        m.ram_settled()?;
        println!("  RAM's other {filled} experts read in {:.2} s, before the prompt (KEYHOLE_RAM_FILL)", filling.elapsed().as_secs_f64());
    }
    let t0 = Instant::now();
    // KEYHOLE_READS=N,N,...: the prompt's last tokens as reads of their own after the rest, N tokens each in the
    // order given, each timed: a session's reads of those sizes at the depth the rest leaves. KEYHOLE_READS=@KINDS.bin
    // (lab/qhot_sessions.py `tokens`: a byte a token, 0 one the model read, 1 of its thinking, 2 of its answer, 3 of
    // a call): the prompt as that session's calls, each run of tokens it read a read of its own, timed, and each
    // reply read as a call of its own where the session wrote it, so that a read comes at its depth and after the
    // text before it. With KEYHOLE_READS_WRITE=1 a reply is written as the session wrote it, token by token with the
    // head's drafts kept where they are its tokens (the floors a call's where the pass begins in one), and timed
    // too; KEYHOLE_READS_FROM=N: the calls that end at position N or before are read as one prompt first.
    let asked = std::env::var("KEYHOLE_READS").unwrap_or_default();
    let (calls, kinds): (Vec<(usize, bool)>, Vec<u8>) = match asked.strip_prefix('@') {
        Some(kinds) => {
            let kinds = std::fs::read(kinds)?;
            assert!(kinds.len() == prompt.len(), "KEYHOLE_READS: {} kinds for a prompt of {} tokens", kinds.len(), prompt.len());
            let mut calls: Vec<(usize, bool)> = kinds.chunk_by(|a, b| (*a == 0) == (*b == 0)).map(|run| (run.len(), run[0] == 0)).collect();
            // The calls before KEYHOLE_READS_FROM as one read.
            let from = std::env::var("KEYHOLE_READS_FROM").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            let (mut first, mut taken) = (0, 0);
            while taken < calls.len() && first + calls[taken].0 <= from {
                first += calls[taken].0;
                taken += 1;
            }
            if taken > 1 {
                calls.splice(..taken, [(first, false)]);
            }
            (calls, kinds)
        }
        None => {
            let reads: Vec<usize> = asked.split(',').filter_map(|n| n.trim().parse().ok()).collect();
            let first = prompt.len().checked_sub(reads.iter().sum::<usize>()).filter(|&n| n > 0).expect("KEYHOLE_READS asks for more tokens than the prompt has after its first");
            (std::iter::once((first, false)).chain(reads.into_iter().map(|n| (n, true))).collect(), vec![])
        }
    };
    let writes = std::env::var_os("KEYHOLE_READS_WRITE").is_some_and(|v| v != "0");
    let (mut logits, mut at) = (vec![], 0);
    crate::gpu::submits_said("before the prompt");
    for &(n, read) in &calls {
        let t = Instant::now();
        let written = !read && writes && at > 0 && !kinds.is_empty();
        if written {
            let (reply, kind) = (&prompt[at..at + n], &kinds[at..at + n]);
            let mut run = 0;
            while run < n {
                (m.sampled, m.draws) = (Some(kind[run] == 3), None);
                m.write(reply[run], &mut |after, _| {
                    run += 1;
                    if run == n {
                        logits = after.logits.to_vec();
                    }
                    (reply[run.min(n - 1)], run < n)
                })?;
            }
        } else {
            logits = m.batch(&prompt[at..at + n], false)?;
        }
        let s = t.elapsed().as_secs_f64();
        if calls.len() > 1 {
            println!("{} of {n} tokens after {at}: {:.1} ms = {:.1} tok/s", if read { "read" } else if written { "written" } else { "text" }, 1e3 * s, n as f64 / s);
        }
        at += n;
    }
    crate::gpu::submits_said("of the prompt");
    // KEYHOLE_DUMP_ATTN=DIR: the last sparse-attention layer's rows of the read's last piece, for `kbench attn`.
    if let Some(dir) = std::env::var_os("KEYHOLE_DUMP_ATTN") {
        let last = calls.last().map_or(0, |c| c.0);
        dump_attention(&m, Path::new(&dir), prompt.len(), last)?;
    }
    // KEYHOLE_PARK_PROBE=FILE (park.rs): the prompt's context parked, another conversation (FILE's tokens) read from
    // position 0, and the prompt's taken back before anything is written; with --follow against a run without it, the
    // logits of every written token are the same to the bit where parking is exact.
    if let Some(other) = std::env::var_os("KEYHOLE_PARK_PROBE") {
        let other: Vec<u32> = std::fs::read(&other)?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let t = Instant::now();
        let parked = m.park(0).ok_or_else(|| io::Error::other(format!("the context was not parked: {}", m.park_refused().unwrap_or("?"))))?;
        m.gpu.wait();
        let (pos, bytes, parked_s) = (parked.pos, parked.bytes, t.elapsed().as_secs_f64());
        let t = Instant::now();
        m.reset();
        m.batch(&other, false)?;
        let other_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        m.unpark(parked, &prompt)?;
        m.gpu.wait();
        println!(
            "parked: {pos} positions, {:.3} GB in RAM, in {parked_s:.3} s; another conversation's {} tokens read in {other_s:.2} s; taken back in {:.3} s",
            bytes as f64 / 1e9,
            other.len(),
            t.elapsed().as_secs_f64()
        );
    }
    // --foresight OUT.bin: h′, the picks and VRAM's experts of every written position (foresight.rs);
    // the record from here on, the prompt read as without it.
    let mut foresight = file("--foresight").map(|p| super::foresight::Foresight::create(&p, &m, prompt.len())).transpose()?;
    m.record = foresight.is_some();
    // --passes OUT.bin: every run's picks, the ones taken back too, VRAM's experts and the moves (foresight.rs `Passes`).
    let mut passes = file("--passes").map(|p| super::foresight::Passes::create(&p, &mut m, prompt.len())).transpose()?;
    let written_only = file("--learn-written");
    let mut learned: Vec<u16> = m.routed.iter().filter(|_| written_only.is_none()).map(|&e| e as u16).collect();
    let (prompt_s, prompt_stats) = (t0.elapsed().as_secs_f64(), std::mem::take(&mut m.stats));
    let after_prompt = m.kvram_report(); // KEYHOLE_KVRAM: the caches' counts the prompt leaves, beside the run's at its end
    let t0 = Instant::now();
    // Each token is chosen from the logits after the one before it, then run (`write`: a step,
    // or with --head a pass that may run several); the last is run as the others are.
    let (mut written, mut all, mut run) = (vec![], vec![], 0);
    // The most likely token, and no logits kept: the GPU finds it (`write_most_likely`), as `pick` would.
    let greedy = sampler.greedy() && !keep && follow.is_none();
    // The draws ahead (`Qwen4::draws`): one number a token, from the seed, also where a kept run's
    // tokens are followed (they were drawn with the same numbers, and the sampler does not draw here).
    let draws = sampler.draws();
    // A token the pass decides (KEYHOLE_REJECT: `Qwen4::write`) in place of the draw, which takes its number all the same.
    let mut choose = |row: Row, decided: Option<u32>, written: &mut Vec<u32>| {
        written.push(follow.as_ref().map_or_else(
            || {
                let drawn = sampler.pick_row(row).0;
                decided.unwrap_or(drawn)
            },
            |f| f.written[written.len()],
        ));
        if keep {
            all.extend_from_slice(row.logits);
        }
    };
    if tokens > 0 {
        choose(Row { logits: &logits, few: None }, None, &mut written);
    }
    // The reply's first tokens: when each of these many was written, and how many of their
    // picks VRAM held (of all their picks), for what follows a long prompt.
    const FIRSTS: [usize; 3] = [1, 10, 50];
    let mut firsts: Vec<(usize, f64, usize, usize)> = vec![];
    while run < tokens {
        let token = written[run];
        let traced = foresight.as_ref().map(|_| (m.vram_held(), m.pos)); // VRAM's experts as the pass begins
        if greedy {
            m.write_most_likely(token, &mut |best| {
                run += 1;
                if run < tokens {
                    written.push(best);
                }
                run < tokens
            })?;
        } else {
            m.draws = draws.map(|d| d.skip(written.len()));
            m.write(token, &mut |row, decided| {
                run += 1;
                if run < tokens {
                    choose(row, decided, &mut written);
                }
                (*written.last().unwrap(), run < tokens)
            })?;
        }
        learned.extend(m.routed.iter().map(|&e| e as u16));
        if let (Some(f), Some((held, first))) = (foresight.as_mut(), traced) {
            f.pass(&m, &held, first, |p| if p < prompt.len() { prompt[p] } else { written[p - prompt.len()] })?;
        }
        if let Some(p) = passes.as_mut() {
            p.drain(&mut m)?;
        }
        while firsts.len() < FIRSTS.len() && run >= FIRSTS[firsts.len()] {
            let s = &m.stats;
            firsts.push((run, t0.elapsed().as_secs_f64(), s.from_vram, s.from_vram + s.from_ram + s.from_ssd));
        }
    }
    let written_s = t0.elapsed().as_secs_f64();
    if let Some(f) = foresight.take() {
        f.finish()?;
        m.record = false;
    }
    if let Some(p) = passes.take() {
        p.finish(&mut m)?;
    }
    if let Some(path) = learn.or(written_only.as_deref()) {
        Trace::write_wide(path, m.layers, m.used, m.experts, &learned)?;
    }
    if let Some(path) = file("--save") {
        Saved { prompt: prompt.clone(), written: written.clone(), logits: all.clone() }.write(&path, m.vocab)?;
    }
    if let Some(f) = follow.as_ref().filter(|f| !f.logits.is_empty()) {
        let (mut sum, mut same) = (0.0, 0);
        for t in 1..tokens {
            let (k, s) = kl(&f.logits[t * m.vocab..][..m.vocab], &all[t * m.vocab..][..m.vocab]);
            (sum, same) = (sum + k, same + s as usize);
        }
        let n = tokens.saturating_sub(1).max(1);
        println!("against the kept run, on the {} tokens it wrote after the first: same most likely token at {same} ({:.1}%), KL {:.2e} on average", tokens.saturating_sub(1), 100.0 * same as f64 / n as f64, sum / n as f64);
        if draws.is_some() {
            // Drawn again from these logits with the seed's numbers, one a token in order: the
            // kept run's tokens where it drew them so and these logits are its own.
            let mut again = crate::sampling::Sampler::new(number("--temperature"), number("--top-p"), number("--top-k").map(|k| k as usize), number("--seed").map_or(1, |s| s as u64));
            let same = (0..tokens).filter(|&t| again.pick(&all[t * m.vocab..][..m.vocab]) == f.written[t]).count();
            println!("  the kept tokens drawn again from these logits with the seed's numbers: the same at {same} of {tokens}");
            // What a drafter whose distribution were the model's would make of it, with its ten or
            // twenty most likely tokens only: the most likely of them, and the draw's (`Draws::pick`).
            let ahead = draws.expect("drawn");
            for most in [10, 20] {
                let (mut best, mut drawn) = (0, 0);
                for t in 0..tokens {
                    let logits = &all[t * m.vocab..][..m.vocab];
                    let mut top: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &l)| (i as u32, l)).collect();
                    top.select_nth_unstable_by(most, |a, b| b.1.total_cmp(&a.1));
                    top.truncate(most);
                    top.sort_by(|a, b| b.1.total_cmp(&a.1));
                    best += (top[0].0 == f.written[t]) as usize;
                    drawn += (ahead.skip(t).pick(1, &top).0 == f.written[t]) as usize;
                }
                println!("  the model's own {most} most likely as a draft: its most likely the token written at {best} of {tokens}, the draw's token at {drawn}");
            }
        }
    }
    let vocab = gguf::read(Path::new(&args[1]))?.tokens;
    println!("--- prompt\n{}\n--- written\n{}\n---", gguf::text(&vocab, &prompt), gguf::text(&vocab, &written));
    println!("written: {written:?}");
    let how = if m.batch_max == 1 { "one token at a time".to_string() } else { format!("in batches of up to {}", m.batch_max) };
    report(&format!("prompt, {how}"), &prompt_stats, prompt_s);
    if tokens > 0 {
        report("written", &m.stats, written_s);
        let times: Vec<String> = firsts.iter().map(|&(n, s, _, _)| format!("{n} in {:.0} ms", 1e3 * s)).collect();
        let shares: Vec<String> = firsts.iter().map(|&(_, _, vram, all)| format!("{:.1}%", 100.0 * vram as f64 / all.max(1) as f64)).collect();
        println!("  the first tokens written: {}; VRAM held {} of their picks", times.join(", "), shares.join(", "));
        let [.., passes, made, kept] = m.turn;
        if passes > 0 {
            println!("  with the head: {passes} passes, {:.2} tokens a pass; {made} drafts made, {kept} kept", tokens as f64 / passes as f64);
            // The passes by the drafts each made, and of those by the drafts that stayed.
            let rows: Vec<String> = (0..SHORT).filter(|&made| m.drafted[made].iter().sum::<usize>() > 0).map(|made| format!("{made} made: {} ({})", m.drafted[made].iter().sum::<usize>(), m.drafted[made][..=made].iter().enumerate().map(|(k, n)| format!("{n} kept {k}")).collect::<Vec<_>>().join(", "))).collect();
            println!("    passes by their drafts: {}", rows.join("; "));
            let [drawn, other, stayed, other_stayed] = m.rejects;
            if drawn > 0 {
                println!("    drafts drawn from the head's distribution and kept by rejection sampling (KEYHOLE_REJECT): {drawn} made, {stayed} kept; of them {other} other than its most likely, {other_stayed} kept");
            }
            let [[step, step_held], [run, run_held]] = m.guessed;
            if step + run > 0 {
                println!("    the first draft step run behind the output on a guess (KEYHOLE_GUESS): {} made, {} held; after a pass of one position {step_held} of {step}, after a checking run {run_held} of {run}", step + run, step_held + run_held);
            }
            if m.chained.iter().sum::<usize>() > 0 {
                let [read, own] = m.chained;
                println!("    the further draft steps run behind the first on the GPU (KEYHOLE_CHAIN): {read} of them a pass's own; {own} run by a pass itself where the chain had not gone on");
                if let Some(said) = m.head.as_ref().and_then(|head| head.chain.as_ref()).and_then(|chain| chain.took.said()) {
                    println!("      {said}");
                }
            }
            if let Some(few) = m.few.as_ref().filter(|few| few.counted[0] + few.counted[2] > 0) {
                let [sparse, pairs, whole, most] = few.counted;
                println!("    the logits a pick needs into RAM (KEYHOLE_FEW): {sparse} positions' as {:.1} of their {} rows on average, {most} at most; {whole} positions' whole", pairs as f64 / sparse.max(1) as f64, m.vocab);
                if few.checked[0] > 0 {
                    println!("    held against the whole rows (KEYHOLE_FEW=check): {} positions, the picks differed at {}", few.checked[0], few.checked[1]);
                }
            }
            if let Some(seen) = m.head.as_ref().and_then(|head| head.seen.as_ref()) {
                println!("    the head's list took {} tokens the context held (KEYHOLE_HEAD_SEEN), with room for {} more; they left it for room {} times", seen.added, seen.room, seen.anew);
            }
            if let Some(lookup) = &m.lookup {
                let [passes, alone, made, kept] = lookup.counts;
                println!("    copied from the context (KEYHOLE_LOOKUP): {passes} passes ({alone} with no step of the head's), {made} drafts made, {kept} kept; the copies' floor {:.2}", lookup.floor());
            }
        }
        if let Some(times) = &m.times {
            times.report(m.layers);
            if let Some(jobs) = &m.jobs {
                jobs.report();
            }
        }
    }
    if let Some(line) = after_prompt {
        println!("{line}, after the prompt");
    }
    if let Some(line) = m.kvram_report() {
        println!("{line}");
    }
    Ok(())
}

/// The engine's commands that run this model (main.rs hands them over when the file is a
/// qwen4exp). Each takes --vram-gb G, --ram-gb G and --batch N.
/// The model's states for training a drafting head (lab/headtrain.py). SEQS.bin holds sequences, each a u32 count and
/// its tokens (u32 each). Each is run from position 0 in batches of --batch (256) with the head loaded (--head, whose
/// runs copy the residual rows: `Qwen4::dump`), and OUT.bin gets for every position the model's residual there (f32,
/// [4][d]): what the head reads at the next position, and what the model's output layer makes its logits of (the lab
/// makes them again from it). OUT.bin: three u32 (streams, d, sequences), then each sequence's u32 count, its tokens and
/// its residual rows.
fn dump(args: &[String], warm: &Path, seqs: &Path, out: &Path) -> io::Result<()> {
    use std::io::Write as _;
    let words: Vec<u32> = std::fs::read(seqs)?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let (mut sequences, mut at): (Vec<&[u32]>, usize) = (vec![], 0);
    while at < words.len() {
        let n = words[at] as usize;
        sequences.push(&words[at + 1..at + 1 + n]);
        at += 1 + n;
    }
    let longest = sequences.iter().map(|s| s.len()).max().unwrap_or(0);
    let batch = args.iter().position(|a| a == "--batch").map_or(256, |i| args[i + 1].parse().expect("--batch needs a number"));
    let mut m = open(args, warm, longest + 16, batch)?;
    assert!(m.head.is_some(), "dump needs --head HEAD.gguf: the head's runs copy the residual rows");
    let row = 16 * m.d; // bytes: four streams of f32
    let staging = m.gpu.staging((m.batch_max * row) as u64);
    let mut w = std::io::BufWriter::new(std::fs::File::create(out)?);
    for v in [4, m.d, sequences.len()] {
        w.write_all(&(v as u32).to_le_bytes())?;
    }
    let (t0, mut done) = (Instant::now(), 0);
    for (s, seq) in sequences.iter().enumerate() {
        m.reset();
        let mut resid: Vec<u8> = Vec::with_capacity(seq.len() * row);
        for chunk in seq.chunks(m.batch_max) {
            m.dump = Some((staging.clone(), m.pos));
            m.batch(chunk, false)?;
            m.dump = None;
            m.gpu.read(&[&staging], |_, bytes| resid.extend_from_slice(&bytes[..chunk.len() * row]));
        }
        w.write_all(&(seq.len() as u32).to_le_bytes())?;
        seq.iter().try_for_each(|t| w.write_all(&t.to_le_bytes()))?;
        w.write_all(&resid)?;
        done += seq.len();
        println!("sequence {} of {}: {} positions; {done} in all, {:.0} s", s + 1, sequences.len(), seq.len(), t0.elapsed().as_secs_f64());
    }
    w.flush()
}

pub fn command(args: &[String]) -> io::Result<()> {
    let flag = |name: &str, default: usize| args.iter().position(|a| a == name).map_or(default, |i| args[i + 1].parse().unwrap_or_else(|_| panic!("{name} needs a number")));
    let path = |i: usize| Path::new(&args[i]);
    let files: Vec<String> = args.iter().skip(4).take_while(|a| !a.starts_with("--")).cloned().collect();
    match (args[0].as_str(), args.len()) {
        ("verify", n) if n >= 4 => verify(args, path(2), path(3)),
        ("run", n) if n >= 4 => generate(args, path(2), path(3), flag("--tokens", 20), flag("--ctx", 0), args.iter().position(|a| a == "--learn").map(|i| path(i + 1))),
        ("against", n) if n >= 5 => against(args, path(2), path(3), &files),
        ("back", n) if n >= 4 => back(args, path(2), path(3), flag("--tokens", 16), flag("--ctx", 0)),
        ("mtp", n) if n >= 5 => mtp(args, path(2), path(3), path(4)),
        ("dump", n) if n >= 5 => dump(args, path(2), path(3), path(4)),
        ("timing", n) if n >= 3 => {
            let mut m = open(args, path(2), flag("--ctx", 4096), 1)?;
            println!("{}", m.gpu.name);
            match m.batch_max {
                1 => {
                    let ctx = m.ctx;
                    // --at P,Q,...: the positions a token is timed at (16, 2,000 and 3,000: past 2,050 Flash-Next's indexer
                    // chooses).
                    let at: Vec<usize> = args.iter().position(|a| a == "--at").map_or(vec![16, 2000, 3000], |i| args[i + 1].split(',').map(|p| p.parse().expect("--at takes positions: P,Q,...")).collect());
                    at.iter().filter(|&&pos| pos < ctx).for_each(|&pos| m.time_gpu(pos, 1, 20))
                }
                count => m.time_gpu(0, count, 1),
            }
            Ok(())
        }
        _ => {
            eprintln!("usage, for a qwen4exp model (WARM.bin: routing recorded by run --learn, for the tiers):");
            eprintln!("       engine verify MODEL.gguf WARM.bin CHECK.bin        the whole model against the lab's reference (one token at a time, or --batch N;");
            eprintln!("              --steps N: the first N tokens as written ones, then the rest as a prompt;");
            eprintln!("              --from F: a long text's check file, whose values are of positions F on; --picks OUT.bin: the run's picks written");
            eprintln!("              --picture ROWS.bin: the prompt holds a picture, its rows as `engine vision` writes them;");
            eprintln!("              --ctx N: a context of N positions, whose keys share their buffers with the VRAM experts; with KEYHOLE_ROOM_X=X in the");
            eprintln!("              environment a position counts X times for the keys' room, so that the file's few tokens reach experts, which move or leave)");
            eprintln!("       engine run MODEL.gguf WARM.bin PROMPT.bin [--tokens N] [--ctx N] [--learn OUT.bin]  the prompt's tokens (u32 each) in batches, then N more");
            eprintln!("       engine dump MODEL.gguf WARM.bin SEQS.bin OUT.bin --head HEAD.gguf [--batch N]   for every position of each sequence, the");
            eprintln!("              model's residual (what the head reads, and the output layer's input), for training a head (lab/headtrain.py)");
            eprintln!("              [--foresight OUT.bin]  h′, picks and VRAM's experts of every written position, for lab/foresight.py (slower: not for speeds)");
            eprintln!("              [--passes OUT.bin]  every run's picks, the positions taken back too, VRAM's experts and the moves, for lab/placement.py");
            eprintln!("              [--learn-written OUT.bin]  the routing of the written tokens alone, for a warm-up of what the model writes (then: --warm-written)");
            eprintln!("              [--save RUN.bin | --follow RUN.bin]   keep the run, or write a kept run's tokens and say how far from its logits");
            eprintln!("              [--temperature T] [--top-p P] [--top-k K] [--seed S]   each written token drawn as the server draws (sampling.rs), from seed S (1)");
            eprintln!("       never waiting for the SSD while writing: --no-wait 0 [--wanted W] [--stand 0|1|2] [--wait-heaviest N] [--wait-share S]");
            eprintln!("              of a layer's N heaviest wanted experts (1) those memory lacks are waited for, each only if its weight among the ten is at least S (0: whatever it is)");
            eprintln!("       experts moved into VRAM: a step up to --moves N (2, never waiting 8), a long batch many; --still: none");
            eprintln!("       a batch leaves their places in VRAM to the experts written tokens used; with KEYHOLE_WRITTEN=0 in the environment it trades by its own counts alone");
            eprintln!("       RAM keeps its experts by worth (store.rs); --keep lru: by last use, as before");
            eprintln!("       a batch's piece of --long N positions or more ({LONG}) computes its experts on the GPU by expert, those of RAM");
            eprintln!("       that --scratch-from N positions picked ({SCRATCH_FROM}) through a scratch: not a step's bits");
            eprintln!("       a piece of fewer than --trades N positions ({TRADES}) trades no experts between RAM and VRAM (0: every piece trades)");
            eprintln!("       engine against MODEL.gguf WARM.bin PROMPT.bin LOGITS.gguf...  against llama.cpp's logits (llama-results) at every position");
            eprintln!("       engine back MODEL.gguf WARM.bin PROMPT.bin [--at D] [--tokens N] [--ctx N]  the context going back: the prompt and N tokens (16), then a prompt that");
            eprintln!("              differs at token D read from the latest checkpoint before it, against the same read from zero (the same bits with --still and a pinned hot set)");
            eprintln!("       engine timing MODEL.gguf WARM.bin [--ctx N] [--at P,Q,...]   the GPU's part of a token alone (at positions 16, 2000, 3000), and of each kind of kernel");
            eprintln!("       engine mtp MODEL.gguf WARM.bin HEAD.gguf CHECK.bin [--out OURS.bin]   the head that drafts further tokens against the lab's reference of it");
            eprintln!("       writing with that head: --head HEAD.gguf [--draft K] [--sure P]   a pass drafts up to K tokens (3) while the head's confidence stays at P");
            eprintln!("              (0.7, never waiting 0.3), and the model checks them in one short run; verify --steps N --batch 8 --head: the written ones in passes");
            eprintln!("              writing exactly, a pass also drafts up to 7 tokens copied from the context (lookup.rs); KEYHOLE_LOOKUP=0: none, 1: never waiting too");
            eprintln!("       each also takes --vram-gb G --ram-gb G --batch N (run: default {MAX}; the others: 1)");
            eprintln!("       and, through main.rs: check MODEL.gguf CHECK.bin, kernels MODEL.gguf");
            std::process::exit(2);
        }
    }
}
