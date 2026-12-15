use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use yake_next::{
    evaluate_extractor, load_jsonl, reliability_bins, score_single_doc, CalibrationMethod,
    CalibratedRanker, Config, DocumentInput, EvalSummary, Extractor, GbdtConfig, LabeledDocument,
    ModelKind, SourceType, Trainer, TrainingConfig, BASE_FEATURE_NAMES,
};

const DATA_DIR: &str = "/Users/kyle/yake-rust/data";
const MODELS_DIR: &str = "/Users/kyle/yake-rust/models";
const YAKE_SAMPLES_DIR: &str =
    "/Users/kyle/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/yake-rust-1.0.3/src/samples";

fn load_split(filename: &str) -> Vec<LabeledDocument> {
    let path = format!("{DATA_DIR}/{filename}");
    if !Path::new(&path).exists() {
        return Vec::new();
    }
    let raw = fs::read_to_string(&path).expect("read jsonl");
    load_jsonl(&raw).expect("parse jsonl")
}

fn eval_yake_rust(docs: &[LabeledDocument]) -> EvalSummary {
    let mut sum_p5 = 0.0;
    let mut sum_r5 = 0.0;
    let mut sum_f1_5 = 0.0;
    let mut sum_p10 = 0.0;
    let mut sum_r10 = 0.0;
    let mut sum_f1_10 = 0.0;
    let mut sum_ndcg10 = 0.0;
    let mut sum_mrr = 0.0;

    let cfg = yake_rust::Config {
        ngrams: 3,
        ..yake_rust::Config::default()
    };
    let sw = yake_rust::StopWords::predefined("en").unwrap();

    let start = Instant::now();
    for doc in docs {
        let items = yake_rust::get_n_best(10, &doc.content, &sw, &cfg);
        let preds: Vec<(String, Vec<String>, f64)> = items
            .into_iter()
            .map(|it| (it.raw, Vec::new(), it.score))
            .collect();
        let (p5, r5, f1_5, p10, r10, f1_10, ndcg10, mrr) =
            score_single_doc(&preds, &doc.gold_keyphrases);
        sum_p5 += p5;
        sum_r5 += r5;
        sum_f1_5 += f1_5;
        sum_p10 += p10;
        sum_r10 += r10;
        sum_f1_10 += f1_10;
        sum_ndcg10 += ndcg10;
        sum_mrr += mrr;
    }

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let c = docs.len().max(1) as f64;
    EvalSummary {
        num_content_docs: docs.len(),
        num_junk_docs: 0,
        precision_at_5: sum_p5 / c,
        recall_at_5: sum_r5 / c,
        f1_at_5: sum_f1_5 / c,
        precision_at_10: sum_p10 / c,
        recall_at_10: sum_r10 / c,
        f1_at_10: sum_f1_10 / c,
        ndcg_at_10: sum_ndcg10 / c,
        mrr: sum_mrr / c,
        junk_abstention_rate: 0.0,
        mean_content_top1_score: 0.0,
        mean_junk_top1_score: 0.0,
        ece: f64::NAN,
        brier: f64::NAN,
        log_loss: f64::NAN,
        avg_latency_ms: elapsed_ms / c,
    }
}

fn print_header(title: &str) {
    println!("\n=== {} ===", title);
    println!(
        "| {:<36} | {:>5} | {:>5} | {:>5} | {:>5} | {:>6} | {:>5} | {:>6} | {:>6} | {:>6} |",
        "System / Variant", "P@5", "R@5", "F1@5", "F1@10", "NDCG10", "MRR", "ECE", "Brier", "ms/doc"
    );
    println!(
        "|{:-<38}|{:-<7}|{:-<7}|{:-<7}|{:-<7}|{:-<8}|{:-<7}|{:-<8}|{:-<8}|{:-<8}|",
        "", "", "", "", "", "", "", "", "", ""
    );
}

fn print_row(name: &str, s: &EvalSummary) {
    let ece = if s.ece.is_nan() {
        "  N/A ".into()
    } else {
        format!("{:.4}", s.ece)
    };
    let brier = if s.brier.is_nan() {
        "  N/A ".into()
    } else {
        format!("{:.4}", s.brier)
    };
    println!(
        "| {:<36} | {:>5.3} | {:>5.3} | {:>5.3} | {:>5.3} | {:>6.3} | {:>5.3} | {:>6} | {:>6} | {:>6.2} |",
        name,
        s.precision_at_5,
        s.recall_at_5,
        s.f1_at_5,
        s.f1_at_10,
        s.ndcg_at_10,
        s.mrr,
        ece,
        brier,
        s.avg_latency_ms
    );
}

fn collect_calibration_pairs(
    extractor: &Extractor,
    docs: &[LabeledDocument],
) -> (Vec<f64>, Vec<f64>) {
    let mut probs = Vec::new();
    let mut labels = Vec::new();
    for doc in docs {
        let fdoc = extractor.featurize_document(&doc.as_input());
        let gold: std::collections::HashSet<String> = doc
            .gold_keyphrases
            .iter()
            .map(|g| g.trim().to_lowercase())
            .collect();
        for fc in &fdoc.candidates {
            let (p, _) = extractor.ranker.predict_score(
                &fc.features.base,
                &fc.features.html,
                fc.features.has_structure,
                doc.source_type,
                true,
            );
            let y = if yake_next::eval::is_hit(&fc.stats.display, &fc.stats.merged_variants, &gold)
            {
                1.0
            } else {
                0.0
            };
            probs.push(p);
            labels.push(y);
        }
    }
    (probs, labels)
}

fn main() {
    // Dense human-annotated keyphrase corpora (used for supervised training & calibration)
    let inspec_tr = load_split("inspec_train.jsonl");
    let inspec_va = load_split("inspec_val.jsonl");
    let inspec_te = load_split("inspec_test.jsonl");

    let se17_tr = load_split("semeval2017_train.jsonl");
    let se17_va = load_split("semeval2017_val.jsonl");
    let se17_te = load_split("semeval2017_test.jsonl");

    let se10_tr = load_split("semeval2010_train.jsonl");
    let se10_te = load_split("semeval2010_test.jsonl");

    let duc_tr = load_split("duc2001_train.jsonl");
    let duc_va = load_split("duc2001_val.jsonl");
    let duc_te = load_split("duc2001_test.jsonl");

    // Sparse taxonomy / open-web corpora: used UNLABELED for empirical multi-domain
    // background IDF/RIDF + strictly as zero-shot out-of-domain test benchmarks!
    let kptimes_tr = load_split("kptimes_train.jsonl");
    let kptimes_te = load_split("kptimes_test.jsonl");
    let openkp_tr = load_split("openkp_train.jsonl");
    let openkp_te = load_split("openkp_test.jsonl");

    let mut train_dense = Vec::new();
    train_dense.extend(inspec_tr.iter().cloned());
    train_dense.extend(se17_tr.iter().cloned());
    train_dense.extend(se10_tr.iter().cloned());
    train_dense.extend(duc_tr.iter().cloned());

    let mut val_dense = Vec::new();
    val_dense.extend(inspec_va.iter().cloned());
    val_dense.extend(se17_va.iter().cloned());
    val_dense.extend(duc_va.iter().cloned());

    let mut test_dense = Vec::new();
    test_dense.extend(inspec_te.iter().cloned());
    test_dense.extend(se17_te.iter().cloned());
    test_dense.extend(se10_te.iter().cloned());
    test_dense.extend(duc_te.iter().cloned());

    // Unlabeled background corpus = all TRAIN splits across Academic, News, and Open Web
    let mut bg_corpus_docs = train_dense.clone();
    bg_corpus_docs.extend(kptimes_tr.iter().cloned());
    bg_corpus_docs.extend(openkp_tr.iter().cloned());

    println!(
        "Loaded DENSE supervised corpora — Train: {} (Inspec={}, SE17={}, SE10={}, DUC01={}) | Val: {} | Dense Test: {}",
        train_dense.len(),
        inspec_tr.len(),
        se17_tr.len(),
        se10_tr.len(),
        duc_tr.len(),
        val_dense.len(),
        test_dense.len()
    );
    println!(
        "Background unlabeled IDF corpus: {} docs (+KPTimes={}, +OpenKP={}) | OOD Test: KPTimes={}, OpenKP={}",
        bg_corpus_docs.len(),
        kptimes_tr.len(),
        openkp_tr.len(),
        kptimes_te.len(),
        openkp_te.len()
    );
    assert!(
        !train_dense.is_empty() && !test_dense.is_empty(),
        "run scripts/fetch_corpora.py first"
    );

    let mut cfg = Config::default();
    cfg.top_k = 10;
    cfg.min_score = 0.05;

    // Build offline CharNgram extractor + corpus stats strictly from TRAIN splits
    let t_corp = Instant::now();
    let mut char_ext = Extractor::new(cfg.clone());
    for d in &bg_corpus_docs {
        char_ext.ingest_corpus_document(&d.as_input());
    }
    println!(
        "Ingested {} train docs into CharNgram CorpusStats in {:.2}s",
        bg_corpus_docs.len(),
        t_corp.elapsed().as_secs_f64()
    );

    // Optional Model2Vec semantic extractor (potion-base-8M)
    #[cfg(feature = "model2vec")]
    let m2v_base_ext: Option<Extractor> = {
        let model_id = std::env::var("MODEL2VEC_MODEL")
            .unwrap_or_else(|_| "minishlab/potion-base-8M".to_string());
        println!("Loading Model2Vec embedder: {model_id} ...");
        let emb = Arc::new(
            yake_next::Model2VecEmbedder::from_pretrained(&model_id).expect("load Model2Vec"),
        );
        let mut ext = Extractor::new(cfg.clone()).with_embedder(emb);
        let t0 = Instant::now();
        for d in &bg_corpus_docs {
            ext.ingest_corpus_document(&d.as_input());
        }
        println!(
            "Ingested {} train docs into Model2Vec CorpusStats in {:.2}s",
            bg_corpus_docs.len(),
            t0.elapsed().as_secs_f64()
        );
        Some(ext)
    };
    #[cfg(not(feature = "model2vec"))]
    let m2v_base_ext: Option<Extractor> = {
        let _ = Arc::new(());
        None
    };

    // Train Logistic (CharNgram) on dense corpora
    let lr_cfg = TrainingConfig {
        model_kind: ModelKind::Logistic,
        calibration_method: CalibrationMethod::Platt,
        min_calibration_slice_samples: 80,
        max_negatives_per_doc: 0,
        ..TrainingConfig::default()
    };
    let t_lr = Instant::now();
    let (lr_ranker, lr_rep) =
        Trainer::fit_with_report(&char_ext, &train_dense, &val_dense, &lr_cfg).expect("train LR");
    println!(
        "Trained Logistic (CharNgram) on {} rows ({} pos) in {:.2}s",
        lr_rep.train_rows,
        lr_rep.train_positives,
        t_lr.elapsed().as_secs_f64()
    );
    let char_lr_ext = Extractor::new(cfg.clone())
        .with_corpus(char_ext.corpus.clone())
        .with_ranker(lr_ranker);

    // Train Histogram GBRT (CharNgram) on dense corpora
    let gbdt_platt_cfg = TrainingConfig {
        model_kind: ModelKind::Gbdt,
        base_gbdt: GbdtConfig {
            n_estimators: 120,
            learning_rate: 0.07,
            max_depth: 5,
            l2_reg: 8.0,
            l1_reg: 0.2,
            min_child_hessian: 3.0,
            min_split_gain: 0.1,
            max_bins: 32,
            scale_pos_weight: 1.0,
            subsample: 0.8,
            colsample_bytree: 0.8,
            early_stopping_rounds: 15,
            seed: 42,
        },
        calibration_method: CalibrationMethod::Platt,
        min_calibration_slice_samples: 80,
        max_negatives_per_doc: 0,
        ..TrainingConfig::default()
    };
    let t_gb = Instant::now();
    let (char_gbdt_ranker, char_gbdt_rep) =
        Trainer::fit_with_report(&char_ext, &train_dense, &val_dense, &gbdt_platt_cfg)
            .expect("train CharNgram GBRT");
    if let Some(ref s) = char_gbdt_rep.base_gbdt_summary {
        println!(
            "Trained Histogram GBRT (CharNgram) on {} rows in {:.2}s — trees={}, val_logloss={:.4}",
            char_gbdt_rep.train_rows,
            t_gb.elapsed().as_secs_f64(),
            s.trees_built,
            s.best_val_logloss.unwrap_or(0.0)
        );
    }
    let char_gbdt_ext = Extractor::new(cfg.clone())
        .with_corpus(char_ext.corpus.clone())
        .with_ranker(char_gbdt_ranker);

    // Train Histogram GBRT (Model2Vec + Platt AND Model2Vec + PAV Isotonic)
    let mut m2v_gbdt_platt_ext: Option<Extractor> = None;
    let mut m2v_gbdt_iso_ext: Option<Extractor> = None;
    let mut best_ranker_to_save: Option<CalibratedRanker> = None;
    let mut best_corpus_to_save = char_ext.corpus.clone();

    if let Some(ref m2v_base) = m2v_base_ext {
        let t_m = Instant::now();
        let (m2v_platt_ranker, m2v_rep) =
            Trainer::fit_with_report(m2v_base, &train_dense, &val_dense, &gbdt_platt_cfg)
                .expect("train Model2Vec GBRT Platt");
        if let Some(ref s) = m2v_rep.base_gbdt_summary {
            println!(
                "Trained Histogram GBRT (Model2Vec + Platt) on {} rows in {:.2}s — trees={}, val_logloss={:.4}",
                m2v_rep.train_rows,
                t_m.elapsed().as_secs_f64(),
                s.trees_built,
                s.best_val_logloss.unwrap_or(0.0)
            );
            println!("\n=== TOP-15 LEARNED GBRT FEATURE IMPORTANCES (Model2Vec, split gain) ===");
            let mut ranked: Vec<(usize, f64)> = s
                .feature_importances
                .iter()
                .copied()
                .enumerate()
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (rank, (fidx, imp)) in ranked.iter().take(15).enumerate() {
                println!(
                    "  {:>2}. {:<28} {:>6.2}%",
                    rank + 1,
                    BASE_FEATURE_NAMES[*fidx],
                    imp * 100.0
                );
            }
        }

        let mut gbdt_iso_cfg = gbdt_platt_cfg.clone();
        gbdt_iso_cfg.calibration_method = CalibrationMethod::Isotonic;
        let (m2v_iso_ranker, _) =
            Trainer::fit_with_report(m2v_base, &train_dense, &val_dense, &gbdt_iso_cfg)
                .expect("train Model2Vec GBRT Isotonic");

        best_ranker_to_save = Some(m2v_platt_ranker.clone());
        best_corpus_to_save = m2v_base.corpus.clone();

        m2v_gbdt_platt_ext = Some(
            Extractor::new(cfg.clone())
                .with_embedder(m2v_base.embedder.clone())
                .with_corpus(m2v_base.corpus.clone())
                .with_ranker(m2v_platt_ranker),
        );
        m2v_gbdt_iso_ext = Some(
            Extractor::new(cfg.clone())
                .with_embedder(m2v_base.embedder.clone())
                .with_corpus(m2v_base.corpus.clone())
                .with_ranker(m2v_iso_ranker),
        );
    }

    // Evaluate across every held-out dense test split AND zero-shot OOD sparse splits!
    let splits: Vec<(&str, &[LabeledDocument])> = vec![
        ("COMBINED DENSE HELD-OUT TEST (Inspec + SE17 + SE10 + DUC01)", &test_dense),
        ("INSPEC TEST (496 Scientific Abstracts)", &inspec_te),
        ("DUC-2001 TEST (63 Dense-Annotated News Articles)", &duc_te),
        ("SEMEVAL-2017 TEST (100 Dense Scientific/Eng Paragraphs)", &se17_te),
        ("SEMEVAL-2010 TEST (100 CS/Engineering Papers)", &se10_te),
        ("OOD ZERO-SHOT: KPTIMES TEST (500 Sparse NYTimes Articles)", &kptimes_te),
        ("OOD ZERO-SHOT: OPENKP TEST (500 Sparse Open Web Docs)", &openkp_te),
    ];

    for (title, docs) in splits {
        if docs.is_empty() {
            continue;
        }
        print_header(title);
        print_row("yake-rust v1.0.3 (EN stopwords)", &eval_yake_rust(docs));
        print_row("yake-next (Zero-Shot, CharNgram)", &evaluate_extractor(&char_ext, docs, true));
        print_row("yake-next (Logistic, CharNgram)", &evaluate_extractor(&char_lr_ext, docs, true));
        print_row("yake-next (GBRT + Platt, CharNgram)", &evaluate_extractor(&char_gbdt_ext, docs, true));
        if let Some(ref ext) = m2v_gbdt_platt_ext {
            print_row("yake-next (GBRT + Platt, Model2Vec)", &evaluate_extractor(ext, docs, true));
        }
        if let Some(ref ext) = m2v_gbdt_iso_ext {
            print_row("yake-next (GBRT + Isotonic, Model2Vec)", &evaluate_extractor(ext, docs, true));
        }
    }

    // Print 10-bin calibration reliability table on COMBINED DENSE held-out test set
    if let Some(ref ext) = m2v_gbdt_platt_ext {
        let (probs, labels) = collect_calibration_pairs(ext, &test_dense);
        let bins = reliability_bins(&probs, &labels, 10);
        println!("\n=== 10-BIN CALIBRATION RELIABILITY TABLE (Model2Vec GBRT + Platt on Dense Test) ===");
        println!("| {:<11} | {:>7} | {:>10} | {:>13} |", "Prob Bin", "Count", "Mean Pred", "Empirical Pos");
        println!("|{:-<13}|{:-<9}|{:-<12}|{:-<15}|", "", "", "", "");
        for b in bins {
            if b.count > 0 {
                println!(
                    "| [{:.1}, {:.1})  | {:>7} | {:>10.4} | {:>13.4} |",
                    b.lower, b.upper, b.count, b.mean_pred, b.empirical_pos_rate
                );
            }
        }
    }

    // Save pretrained GBRT model + pruned multi-domain background corpus
    fs::create_dir_all(MODELS_DIR).expect("create models dir");
    if let Some(ref ranker) = best_ranker_to_save {
        let model_path = format!("{MODELS_DIR}/en_gbrt.json");
        fs::write(
            &model_path,
            ranker.to_json_compact().expect("serialize ranker"),
        )
        .expect("write model");
        let size_kb = fs::metadata(&model_path).map(|m| m.len() / 1024).unwrap_or(0);
        println!("\nSaved pretrained calibrated GBRT -> {model_path} ({size_kb} KB)");
    }
    best_corpus_to_save.prune_rare(15.0);
    let corpus_path = format!("{MODELS_DIR}/en_corpus_bg.json");
    fs::write(
        &corpus_path,
        best_corpus_to_save
            .to_json_compact()
            .expect("serialize corpus"),
    )
    .expect("write corpus");
    let csize_kb = fs::metadata(&corpus_path).map(|m| m.len() / 1024).unwrap_or(0);
    println!("Saved pruned multi-domain background CorpusStats -> {corpus_path} ({csize_kb} KB)");

    // Run YAKE's own 3 official articles with the REAL-CORPUS-TRAINED GBRT + Model2Vec!
    if let Some(ref ext) = m2v_gbdt_platt_ext {
        println!("\n=== YAKE OFFICIAL DEMOS WITH REAL-CORPUS-TRAINED GBRT + MODEL2VEC ===");
        let y_cfg = yake_rust::Config {
            ngrams: 3,
            ..yake_rust::Config::default()
        };
        let sw = yake_rust::StopWords::predefined("en").unwrap();
        for (label, fname) in [
            ("Google acquiring Kaggle", "test_google.txt"),
            ("GitLab acquires Gitter", "test_gitter.txt"),
            ("Genius pivots to video", "test_genius.txt"),
        ] {
            let txt = fs::read_to_string(format!("{YAKE_SAMPLES_DIR}/{fname}")).expect("read");
            let y_out: Vec<String> = yake_rust::get_n_best(10, &txt, &sw, &y_cfg)
                .into_iter()
                .map(|k| format!("{} ({:.3})", k.raw, k.score))
                .collect();
            let yn_out = ext.extract(&DocumentInput::plain_text(&txt, SourceType::News));
            println!("\n--- {} ({}) ---", label, fname);
            println!("yake-rust       : {:?}", &y_out[..y_out.len().min(8)]);
            let yn_fmt: Vec<String> = yn_out
                .keyphrases
                .iter()
                .take(10)
                .map(|k| format!("{} (p={:.2})", k.text, k.score))
                .collect();
            println!("yake-next GBRT  : {:?}", yn_fmt);
        }
    }
}
