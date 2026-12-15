use yake_next::corpus::compute_ridf;
use yake_next::embed::{
    are_contrasting_siblings, cosine_similarity, masked_doc_shift, select_mmr, MmrCandidate,
};
use yake_next::pos::EnglishPosTagger;
use yake_next::tokenize::{extract_candidates, tokenize_document};
use yake_next::{
    detect_language, load_jsonl, parse_document, reliability_bins, strip_html_naive,
    CalibrationMethod, CalibratedRanker, CharNgramEmbedder, Config, CorpusStats, DocumentInput,
    Embedder, Extractor, GbdtConfig, GbdtModel, IsotonicCalibrator, LabeledDocument,
    PlattCalibrator, SourceType, Trainer, TrainingConfig, ZoneKind,
};

#[test]
fn test_html_boilerplate_removal_and_section_alignment() {
    let html = r#"
    <!DOCTYPE html>
    <html>
    <head>
        <title>Zero-Copy Serialization in Rust | Acme Engineering</title>
        <meta name="description" content="How zero-copy deserialization cuts memory allocation in high-throughput Rust services.">
    </head>
    <body>
        <nav class="navbar">
            <a href="/">Home</a>
            <a href="/pricing">Pricing</a>
            <a href="/login">Sign In</a>
            <a href="/careers">Careers</a>
        </nav>
        <div id="cookie-banner">We use cookies to personalize ads. Accept all cookies.</div>
        <main>
            <article>
                <h1>Zero-Copy Serialization in Rust</h1>
                <p>Modern network services spend huge CPU cycles parsing wire formats. Using <strong>zero-copy serialization</strong> avoids heap allocations entirely.</p>
                <h2>Memory Alignment Guarantees</h2>
                <p>Archived buffers enforce strict memory alignment guarantees so pointers can be cast safely without copying bytes.</p>
                <h2>Benchmarking Rkyv and Cap'n Proto</h2>
                <p>In microbenchmarks, <code>rkyv</code> and <code>Cap'n Proto</code> outperform JSON by an order of magnitude for zero-copy deserialization.</p>
            </article>
        </main>
        <aside class="sidebar">Subscribe to our newsletter! Follow us on Twitter!</aside>
        <footer>Copyright 2026 Acme Corp. Privacy Policy. Terms of Service.</footer>
    </body>
    </html>
    "#;

    let parsed = parse_document(html, true, Some("https://acme.example/blog/zero-copy"));
    assert!(parsed.quality.is_html);
    assert!(parsed.quality.has_explicit_structure);
    assert_eq!(parsed.title_text, "Zero-Copy Serialization in Rust");

    // Boilerplate chrome should be excluded from body text
    let lower_body = parsed.body_text.to_lowercase();
    assert!(!lower_body.contains("accept all cookies"));
    assert!(!lower_body.contains("privacy policy"));
    assert!(!lower_body.contains("subscribe to our newsletter"));

    // Structural zones & section linkage should be intact
    assert!(parsed.blocks.iter().any(|b| b.zone == ZoneKind::Title));
    assert!(parsed.blocks.iter().any(|b| b.zone == ZoneKind::H1));
    assert!(parsed.blocks.iter().any(|b| b.zone == ZoneKind::H2));

    let lang = detect_language(&parsed.body_text, Some("eng"));
    let tagger = EnglishPosTagger::default();
    let (tok_sents, _, _) = tokenize_document(&parsed, &lang, Some(&tagger));
    let cands = extract_candidates(&parsed, &tok_sents, &lang);

    // "zero-copy serialization" is in Title/H1 AND echoed in Body -> heading_body_corroborated!
    let zc = cands
        .get("zero-copy serialization")
        .expect("should preserve technical hyphenated phrase zero-copy serialization");
    assert!(zc.in_title || zc.in_h1);
    assert!(zc.body_tf >= 1);
    assert!(zc.heading_body_corroborated());

    // "memory alignment guarantee" (lemmatized!) is in H2 AND echoed under that exact section
    let mag = cands
        .get("memory alignment guarantee")
        .or_else(|| cands.get("memory alignment guarantees"))
        .expect("should extract section heading phrase");
    assert!(mag.in_h2);
    assert!(mag.section_heading_aligned());

    // Naive HTML stripping retains boilerplate (showing why raw YAKE degrades on HTML)
    let naive = strip_html_naive(html).to_lowercase();
    assert!(naive.contains("accept all cookies"));
    assert!(naive.contains("privacy policy"));
}

#[test]
fn test_language_and_script_detection_multilingual() {
    let en = detect_language(
        "When building distributed systems, engineers rely on consensus protocols like Raft to ensure fault tolerance. This approach keeps every replicated state machine consistent even when network links fail.",
        None,
    );
    assert_eq!(en.lang_code, "eng");
    assert!(en.has_case);
    assert!(en.is_whitespace_delimited);
    assert!(!en.capitalizes_all_nouns);

    let de = detect_language(
        "Verteilte Datenbanken nutzen Konsensalgorithmen wie Raft für Fehlertoleranz und hohe Verfügbarkeit.",
        None,
    );
    assert_eq!(de.lang_code, "deu");
    assert!(de.has_case);
    assert!(de.capitalizes_all_nouns);

    let ja = detect_language(
        "分散データベースシステムでは、レプリケーションとコンセンサスアルゴリズムが耐障害性を保証します。",
        None,
    );
    assert!(!ja.has_case);
    assert!(!ja.is_whitespace_delimited);

    let zh = detect_language(
        "分布式数据库系统通过共识算法和分片机制实现高可用性和线性扩展能力。",
        None,
    );
    assert!(!zh.has_case);
    assert!(!zh.is_whitespace_delimited);

    let ar = detect_language(
        "تعتمد قواعد البيانات الموزعة على خوارزميات الإجماع لضمان التسامح مع الأعطال والتوافر العالي.",
        None,
    );
    assert!(!ar.has_case);
    assert!(ar.is_whitespace_delimited);

    let ru = detect_language(
        "Распределённые базы данных используют алгоритмы консенсуса для обеспечения отказоустойчивости.",
        None,
    );
    assert_eq!(ru.lang_code, "rus");
    assert!(ru.has_case);
    assert!(ru.is_whitespace_delimited);
}

#[test]
fn test_technical_tokens_and_inline_acronym_merging() {
    let text = "Retrieval-Augmented Generation (RAG) improves factual grounding in production systems. \
                Engineers deploy RAG with HTTP/3 and C++ vector kernels to mitigate CVE-2026-1234.";
    let parsed = parse_document(text, false, None);
    let lang = detect_language(&parsed.body_text, Some("eng"));
    let tagger = EnglishPosTagger::default();
    let (sents, _, _) = tokenize_document(&parsed, &lang, Some(&tagger));
    let cands = extract_candidates(&parsed, &sents, &lang);

    assert!(cands.contains_key("http/3"), "should preserve HTTP/3");
    assert!(cands.contains_key("c++"), "should preserve C++");
    assert!(
        cands.contains_key("cve-2026-1234"),
        "should preserve CVE-2026-1234"
    );

    // Inline acronym "RAG" should be merged into "retrieval-augmented generation"
    let rag_full = cands
        .get("retrieval-augmented generation")
        .expect("should keep expanded acronym phrase");
    assert!(rag_full.total_tf >= 2, "acronym TF should pool into full phrase");
    assert!(
        rag_full.merged_variants.iter().any(|v| v == "RAG"),
        "RAG should appear in merged_variants"
    );
}

#[test]
fn test_corpus_ridf_and_source_conditioning_without_stopwords() {
    // Bursty domain term: appears 5 times each in 4 out of 100 docs (cf=20, df=4)
    let bursty_ridf = compute_ridf(100.0, 4.0, 20.0);
    // Stopword-like term: appears ~1 time randomly across 60 out of 100 docs (cf=90, df=60)
    let stopword_ridf = compute_ridf(100.0, 60.0, 90.0);
    assert!(
        bursty_ridf > stopword_ridf + 1.0,
        "bursty term RIDF ({bursty_ridf:.3}) should strongly exceed Poisson stopword RIDF ({stopword_ridf:.3})"
    );

    // Build a small Docs corpus where "documentation" and "click" appear on every page,
    // while "raft consensus" only bursts in one doc.
    let mut corpus = CorpusStats::new();
    let docs = [
        "Documentation overview. Click install to configure PostgreSQL replication and WAL archiving. PostgreSQL replication ensures durable failover.",
        "Documentation overview. Click install to deploy Kubernetes ingress controllers and TLS certificates. Kubernetes ingress routes HTTP traffic.",
        "Documentation overview. Click install to monitor Prometheus metrics and Alertmanager rules. Prometheus metrics track latency.",
        "Documentation overview. Click install to configure Redis cluster sharding and sentinel failover. Redis cluster scales memory.",
        "Documentation overview. Click install to build Raft consensus state machines and log compaction. Raft consensus prevents split-brain.",
        "Documentation overview. Click install to tune Kafka partitions and consumer groups. Kafka partitions parallelize throughput.",
    ];
    let tagger = EnglishPosTagger::default();
    for d in &docs {
        corpus.ingest_document(&DocumentInput::plain_text(d, SourceType::Docs), Some(&tagger), None);
    }

    let doc_sig = corpus.query_candidate("documentation", &["documentation".into()], "eng", SourceType::Docs, None);
    let raft_sig = corpus.query_candidate(
        "raft consensus",
        &["raft".into(), "consensus".into()],
        "eng",
        SourceType::Docs,
        None,
    );

    assert!(
        doc_sig.corpus_stopword_score > 0.5,
        "ubiquitous source boilerplate 'documentation' should get high corpus_stopword_score ({:.3})",
        doc_sig.corpus_stopword_score
    );
    assert!(
        raft_sig.source_idf > doc_sig.source_idf,
        "topical term 'raft consensus' IDF ({:.3}) should exceed boilerplate IDF ({:.3})",
        raft_sig.source_idf,
        doc_sig.source_idf
    );

    // Serialization + decay round-trip
    corpus.decay_all(0.9);
    let json = corpus.to_json().expect("serialize corpus");
    let loaded = CorpusStats::from_json(&json).expect("deserialize corpus");
    assert!(loaded.source_buckets.contains_key("eng:docs"));
}

#[test]
fn test_char_ngram_embedder_morphology_mde_and_mmr() {
    let emb = CharNgramEmbedder::new(256);
    let vecs = emb.embed_batch(&[
        "vector quantization",
        "vector quantizations",
        "baking sourdough bread",
        "Vector quantization compresses high-dimensional embeddings to reduce memory bandwidth.",
    ]);

    let sim_morph = cosine_similarity(&vecs[0], &vecs[1]);
    let sim_unrelated = cosine_similarity(&vecs[0], &vecs[2]);
    assert!(
        sim_morph > 0.75 && sim_morph > sim_unrelated + 0.5,
        "morphological variants should have high cosine ({sim_morph:.3}) vs unrelated ({sim_unrelated:.3})"
    );

    let shift_rel = masked_doc_shift(&vecs[3], &vecs[0], 3, 25);
    let shift_unrel = masked_doc_shift(&vecs[3], &vecs[2], 3, 25);
    assert!(
        shift_rel > shift_unrel,
        "masking relevant phrase should shift doc embedding more ({shift_rel:.4} vs {shift_unrel:.4})"
    );

    // MMR should preserve intrinsic calibrated probabilities on selected items
    let items = vec![
        MmrCandidate {
            item: "vector quantization".to_string(),
            score: 0.91,
            embedding: vecs[0].clone(),
            canonical: "vector quantization".to_string(),
            independent_tf: 2,
            distinct_super_phrases: 0,
            propn_ratio: 0.0,
            is_maximal_np: true,
            source_idf: 3.5,
        },
        MmrCandidate {
            item: "vector quantizations".to_string(),
            score: 0.89,
            embedding: vecs[1].clone(),
            canonical: "vector quantizations".to_string(),
            independent_tf: 1,
            distinct_super_phrases: 0,
            propn_ratio: 0.0,
            is_maximal_np: true,
            source_idf: 3.5,
        },
        MmrCandidate {
            item: "baking sourdough bread".to_string(),
            score: 0.72,
            embedding: vecs[2].clone(),
            canonical: "baking sourdough bread".to_string(),
            independent_tf: 2,
            distinct_super_phrases: 0,
            propn_ratio: 0.0,
            is_maximal_np: true,
            source_idf: 4.0,
        },
    ];
    let selected = select_mmr(items, 2, 0.70);
    assert_eq!(selected.len(), 2);
    assert_eq!(selected[0].0, "vector quantization");
    assert!((selected[0].1 - 0.91).abs() < 1e-9);
    assert_eq!(selected[1].0, "baking sourdough bread");
    assert!((selected[1].1 - 0.72).abs() < 1e-9);
}

#[test]
fn test_gbdt_residual_boosting_and_calibrators() {
    // Simple synthetic separable task verifying Newton-step GBDT + residual init_margins
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..80 {
        let f0 = (i as f64 - 40.0) / 10.0;
        let f1 = if i % 2 == 0 { 1.0 } else { -1.0 };
        let label = if f0 + 0.5 * f1 > 0.0 { 1.0 } else { 0.0 };
        x.push(vec![f0, f1]);
        y.push(label);
    }

    let model = GbdtModel::fit(&x, &y, None, &GbdtConfig::default()).expect("fit gbdt");
    let pos_margin = model.predict_margin(&[3.0, 1.0]);
    let neg_margin = model.predict_margin(&[-3.0, -1.0]);
    assert!(pos_margin > neg_margin + 1.5);

    // Platt & PAV Isotonic calibration must be monotonic and bounded in [0, 1]
    let margins: Vec<f64> = x.iter().map(|r| model.predict_margin(r)).collect();
    let platt = PlattCalibrator::fit(&margins, &y);
    let iso = IsotonicCalibrator::fit(&margins, &y);
    assert!(platt.calibrate(pos_margin) > platt.calibrate(neg_margin));
    assert!(iso.calibrate(pos_margin) >= iso.calibrate(neg_margin));
    assert!((0.0..=1.0).contains(&platt.calibrate(0.0)));
    assert!((0.0..=1.0).contains(&iso.calibrate(0.0)));
}

#[test]
fn test_end_to_end_training_calibration_abstention_and_serialization() {
    let train_docs = vec![
        LabeledDocument {
            content: "<html><head><title>WebAssembly Component Model</title></head><body><nav>Home Login Pricing</nav><article><h1>WebAssembly Component Model</h1><p>The WebAssembly Component Model lets Rust and Python modules share typed interfaces via WIT bindings. WebAssembly Component Model improves sandboxing.</p></article><footer>Copyright 2026</footer></body></html>".into(),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec!["webassembly component model".into(), "wit bindings".into(), "sandboxing".into()],
        },
        LabeledDocument {
            content: "<html><head><title>Clickbait Title You Won't Believe</title></head><body><article><h1>Clickbait Title You Won't Believe</h1><h2>Overview</h2><p>PostgreSQL vacuum tuning reduces table bloat and prevents transaction ID wraparound in write-heavy workloads. Autovacuum workers reclaim dead tuples continuously.</p></article></body></html>".into(),
            is_html: true,
            source_type: SourceType::Blog,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec!["postgresql vacuum tuning".into(), "table bloat".into(), "transaction id wraparound".into(), "autovacuum workers".into()],
        },
        LabeledDocument {
            content: "FlashAttention fuses softmax and matrix multiplication in GPU SRAM to eliminate HBM memory bottlenecks during transformer self-attention. Tiling keeps intermediate attention matrices on-chip.".into(),
            is_html: false,
            source_type: SourceType::Academic,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec!["flashattention".into(), "gpu sram".into(), "hbm memory bottlenecks".into(), "transformer self-attention".into()],
        },
        LabeledDocument {
            content: "<html><body><nav>Home Pricing Sign In</nav><div>404 Not Found. Please log in to continue.</div><footer>Privacy Policy Terms</footer></body></html>".into(),
            is_html: true,
            source_type: SourceType::Generic,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![], // Junk doc -> should abstain!
        },
    ];

    let mut test_cfg = Config::default();
    test_cfg.min_score = 0.15;
    let mut extractor = Extractor::new(test_cfg);
    for d in &train_docs {
        extractor.ingest_corpus_document(&d.as_input());
    }

    let ranker = Trainer::fit(
        &extractor,
        &train_docs,
        &train_docs,
        &TrainingConfig {
            calibration_method: CalibrationMethod::Platt,
            ..TrainingConfig::default()
        },
    )
    .expect("trainer should fit base + residual html + calibrator");

    // Verify ranker JSON round-trip
    let ranker_json = ranker.to_json().expect("serialize ranker");
    let loaded_ranker = CalibratedRanker::from_json(&ranker_json).expect("deserialize ranker");
    extractor = extractor.with_ranker(loaded_ranker);

    // Test on a fresh unseen technical HTML page
    let test_html = "<html><head><title>B-Tree Index Compression</title></head><body><nav>Home Login Pricing</nav><article><h1>B-Tree Index Compression</h1><p>Prefix truncation and B-Tree index compression reduce page splits and improve buffer pool hit rates in relational databases.</p></article><footer>Privacy Policy</footer></body></html>";
    let res = extractor.extract(&DocumentInput::html(test_html, SourceType::Docs));
    assert!(!res.keyphrases.is_empty());
    for kp in &res.keyphrases {
        assert!((0.0..=1.0).contains(&kp.score), "score must be in [0, 1]");
    }

    // Verify base-only extraction also works identically on plain text
    let base_res = extractor.extract_base_only(&DocumentInput::plain_text(
        "Prefix truncation and B-Tree index compression reduce page splits and improve buffer pool hit rates.",
        SourceType::Docs,
    ));
    assert!(!base_res.keyphrases.is_empty());

    // Verify JSONL loader compatibility
    let jsonl = r#"{"content":"Rust borrow checker enforces memory safety.","is_html":false,"source_type":"docs","keyphrases":["rust borrow checker","memory safety"]}"#;
    let parsed_jsonl = load_jsonl(jsonl).expect("parse jsonl");
    assert_eq!(parsed_jsonl.len(), 1);
    assert_eq!(parsed_jsonl[0].gold_keyphrases.len(), 2);
}

#[test]
fn test_histogram_gbdt_nonlinear_interaction_early_stopping_and_importances() {
    // Non-linear quadrant interaction (analogous to `in_heading && body_corroborated`)
    // plus 2 pure-noise features: verifies histogram GBRT captures interactions, stops
    // cleanly with validation early stopping, and concentrates split gain on signal features.
    let mut x_train = Vec::new();
    let mut y_train = Vec::new();
    let mut x_val = Vec::new();
    let mut y_val = Vec::new();

    for i in 0..320 {
        let a = ((i * 29) % 100) as f64 / 50.0 - 1.0;
        let b = ((i * 53) % 100) as f64 / 50.0 - 1.0;
        let noise1 = ((i * 17) % 100) as f64 / 50.0 - 1.0;
        let noise2 = ((i * 31) % 100) as f64 / 50.0 - 1.0;
        let label = if a > 0.0 && b > 0.0 { 1.0 } else { 0.0 };
        if i < 240 {
            x_train.push(vec![a, b, noise1, noise2]);
            y_train.push(label);
        } else {
            x_val.push(vec![a, b, noise1, noise2]);
            y_val.push(label);
        }
    }

    let cfg = GbdtConfig {
        n_estimators: 80,
        learning_rate: 0.12,
        max_depth: 3,
        l2_reg: 1.0,
        l1_reg: 0.05,
        min_child_hessian: 0.5,
        min_split_gain: 0.01,
        max_bins: 16,
        scale_pos_weight: 1.0,
        subsample: 0.9,
        colsample_bytree: 1.0,
        early_stopping_rounds: 10,
        seed: 7,
    };

    let (model, summary) = GbdtModel::fit_with_validation(
        &x_train,
        &y_train,
        None,
        Some((&x_val, &y_val, None)),
        &cfg,
    )
    .expect("fit histogram gbdt with validation");

    assert!(summary.trees_built >= 5);
    assert!(
        summary.best_val_logloss.unwrap() < 0.15,
        "expected val logloss < 0.15, got {:?}",
        summary.best_val_logloss
    );

    // Check quadrant predictions (only +/+ is positive!)
    assert!(model.predict_margin(&[0.7, 0.7, 0.2, -0.3]) > 1.0);
    assert!(model.predict_margin(&[-0.7, -0.7, -0.4, 0.5]) < -1.0);
    assert!(model.predict_margin(&[0.7, -0.7, 0.1, 0.1]) < -1.0);
    assert!(model.predict_margin(&[-0.7, 0.7, 0.0, 0.0]) < -1.0);

    // Feature importances must sum to 1.0 and concentrate overwhelmingly on signal features [0, 1]
    let imp_sum: f64 = model.feature_importances.iter().sum();
    assert!((imp_sum - 1.0).abs() < 1e-6);
    assert!(model.feature_importances[0] + model.feature_importances[1] > 0.85);

    // Reliability bins sanity check
    let probs: Vec<f64> = x_val
        .iter()
        .map(|r| 1.0 / (1.0 + (-model.predict_margin(r)).exp()))
        .collect();
    let bins = reliability_bins(&probs, &y_val, 5);
    assert_eq!(bins.len(), 5);
    let total_binned: usize = bins.iter().map(|b| b.count).sum();
    assert_eq!(total_binned, y_val.len());
}

#[test]
fn test_cross_domain_co_hyponym_protection() {
    // Contrasting siblings sharing a head noun across medical, finance, engineering, legal
    assert!(are_contrasting_siblings("type 1 diabetes", "type 2 diabetes"));
    assert!(are_contrasting_siblings(
        "systolic blood pressure",
        "diastolic blood pressure"
    ));
    assert!(are_contrasting_siblings("lung cancer", "breast cancer"));
    assert!(are_contrasting_siblings("read latency", "write latency"));
    assert!(are_contrasting_siblings("public key", "private key"));
    assert!(are_contrasting_siblings("gross margin", "operating margin"));
    assert!(are_contrasting_siblings("civil liability", "criminal liability"));

    // Even with near-identical vectors (sim = 0.99, simulating distributional antonym collapse),
    // contrasting siblings MUST remain in separate slots, while strict nesting MUST collapse!
    let shared_vec = vec![1.0f32; 8];
    let items = vec![
        MmrCandidate {
            item: "read latency".to_string(),
            score: 0.92,
            embedding: shared_vec.clone(),
            canonical: "read latency".to_string(),
            independent_tf: 3,
            distinct_super_phrases: 0,
            propn_ratio: 0.0,
            is_maximal_np: true,
            source_idf: 3.5,
        },
        MmrCandidate {
            item: "write latency".to_string(),
            score: 0.89,
            embedding: shared_vec.clone(),
            canonical: "write latency".to_string(),
            independent_tf: 3,
            distinct_super_phrases: 0,
            propn_ratio: 0.0,
            is_maximal_np: true,
            source_idf: 3.5,
        },
        MmrCandidate {
            item: "data science".to_string(),
            score: 0.85,
            embedding: shared_vec.clone(),
            canonical: "data science".to_string(),
            independent_tf: 3,
            distinct_super_phrases: 1,
            propn_ratio: 0.0,
            is_maximal_np: true,
            source_idf: 3.8,
        },
        MmrCandidate {
            item: "data science community".to_string(),
            score: 0.80,
            embedding: shared_vec,
            canonical: "data science community".to_string(),
            independent_tf: 1,
            distinct_super_phrases: 0,
            propn_ratio: 0.0,
            is_maximal_np: true,
            source_idf: 3.8,
        },
    ];

    let selected: Vec<String> = select_mmr(items, 4, 0.80)
        .into_iter()
        .map(|(s, _)| s)
        .collect();
    assert!(
        selected.contains(&"read latency".to_string())
            && selected.contains(&"write latency".to_string()),
        "contrasting siblings must NOT merge: {selected:?}"
    );
    assert!(
        !(selected.contains(&"data science".to_string())
            && selected.contains(&"data science community".to_string())),
        "strict nesting should collapse to 1 concept slot: {selected:?}"
    );
}

#[test]
fn test_statistical_proper_noun_coreference_safety() {
    let text = "Google Cloud Platform hosts data science competitions on its platform. \
                The platform integrates deeply with Google Cloud Platform. \
                In a post, co-founder Tom Lehman told employees about the pivot. \
                Lehman wrote that Lehman wanted more video. \
                Meanwhile, the Supreme Court issued a ruling after the court heard arguments.";

    let parsed = parse_document(text, false, None);
    let lang = detect_language(&parsed.body_text, Some("eng"));
    let tagger = EnglishPosTagger::default();
    let (sents, _, _) = tokenize_document(&parsed, &lang, Some(&tagger));
    let cands = extract_candidates(&parsed, &sents, &lang);

    // 1. Unambiguous 100%-capitalized person surname `Lehman` MUST merge into `Tom Lehman`
    let tl = cands
        .get("tom lehman")
        .expect("Tom Lehman should be extracted as clean maximal NP");
    assert!(
        !cands.contains_key("lehman"),
        "bare surname 'lehman' should be pooled into 'tom lehman'"
    );
    assert!(tl.total_tf >= 3, "Tom Lehman should accumulate Lehman occurrences");

    // 2. Lowercase common nouns `platform` and `court` MUST NOT corrupt `Google Cloud Platform`
    //    or hijack `Supreme Court`!
    assert!(
        cands.contains_key("google cloud platform"),
        "Google Cloud Platform must stay intact"
    );
    assert!(
        cands.contains_key("platform"),
        "lowercase 'platform' must NOT merge into 'cloud platform'"
    );
    assert!(
        cands.contains_key("court"),
        "lowercase 'court' must NOT merge into 'supreme court'"
    );
}

#[test]
fn test_pretrained_en_gbrt_and_corpus_load() {
    let mut cfg = Config::default();
    cfg.top_k = 8;
    cfg.min_score = 0.03;
    let ext = Extractor::pretrained_en(cfg).expect("pretrained EN GBRT & corpus should load");
    assert!(
        ext.corpus.lang_buckets.contains_key("eng"),
        "pretrained background corpus should contain empirical 'eng' bucket"
    );
    let doc = DocumentInput::plain_text(
        "Google is acquiring Kaggle, a San Francisco platform that hosts data science and machine learning competitions. \
         Kaggle CEO Anthony Goldbloom runs the machine learning competitions platform on Google Cloud Platform.",
        SourceType::News,
    );
    let res = ext.extract(&doc);
    assert!(
        !res.keyphrases.is_empty(),
        "pretrained extractor should return calibrated keyphrases"
    );
    for kp in &res.keyphrases {
        assert!(
            (0.0..=1.0).contains(&kp.score),
            "pretrained GBRT score out of [0,1]: {}",
            kp.score
        );
    }
}

#[test]
fn test_vbg_noun_left_context_syntactic_guard() {
    let text = "Genius is about capturing knowledge and distributing knowledge, not chasing video views or doing Q&As. \
                Meanwhile, the startup raised a funding round to build an operating system for machine learning competitions.";
    let parsed = parse_document(text, false, None);
    let lang = detect_language(&parsed.body_text, Some("eng"));
    let tagger = EnglishPosTagger::default();
    let (sents, _, _) = tokenize_document(&parsed, &lang, Some(&tagger));
    let cands = extract_candidates(&parsed, &sents, &lang);

    // Verbal VBG + NOUN clauses after ADP/CCONJ/VERB/ADV must NOT leak as noun phrases
    assert!(
        !cands.contains_key("capturing knowledge"),
        "ADP + VBG + NOUN should not be chunked as NP"
    );
    assert!(
        !cands.contains_key("distributing knowledge"),
        "CCONJ + VBG + NOUN should not be chunked as NP"
    );
    assert!(
        !cands.contains_key("chasing video view"),
        "ADV + VBG + NOUN should not be chunked as NP"
    );
    assert!(
        !cands.contains_key("doing q&as") && !cands.contains_key("doing q&a"),
        "CCONJ + light VBG + NOUN should not be chunked as NP"
    );

    // Genuine nominal gerund compounds (`DET + VBG + NOUN` and `NOUN + VBG + NOUN`) MUST survive
    assert!(
        cands.contains_key("funding round"),
        "DET + VBG + NOUN ('a funding round') must survive"
    );
    assert!(
        cands.contains_key("operating system"),
        "DET + VBG + NOUN ('an operating system') must survive"
    );
    assert!(
        cands.contains_key("machine learning competition"),
        "NOUN + VBG + NOUN ('machine learning competitions') must survive"
    );
}

#[test]
fn test_extraction_is_deterministic_across_runs_under_ties() {
    // Construct copy with many symmetric equal-priority candidates and a tight `max_candidates` cut
    // so any HashMap iteration-order dependence immediately flakes across repeated runs.
    let copy = "\
Alpha quartz, beta cobalt, gamma nickel, delta copper, epsilon zinc, zeta silver, \
eta platinum, theta titanium, iota tungsten, kappa bronze, lambda brass, mu chrome, \
nu granite, xi basalt, omicron marble, pi slate, rho sandstone, sigma limestone, \
tau obsidian, upsilon jasper, phi onyx, chi opal, psi amber, omega jade. \
Each mineral sample is catalogued under identical inspection rules with equal priority.";

    let mut cfg = Config::default();
    cfg.top_k = 10;
    cfg.max_candidates = 12;
    cfg.min_score = 0.0;
    let ext = Extractor::pretrained_en(cfg).expect("pretrained EN extractor should load");
    let doc = DocumentInput::plain_text(copy, SourceType::Generic);

    let baseline: Vec<(String, String, u64)> = ext
        .extract(&doc)
        .keyphrases
        .into_iter()
        .map(|k| (k.text, k.canonical, k.score.to_bits()))
        .collect();
    assert!(!baseline.is_empty());

    for run in 0..25 {
        let cur: Vec<(String, String, u64)> = ext
            .extract(&doc)
            .keyphrases
            .into_iter()
            .map(|k| (k.text, k.canonical, k.score.to_bits()))
            .collect();
        assert_eq!(
            cur, baseline,
            "run {run} diverged from baseline under HashMap randomization"
        );
    }
}
