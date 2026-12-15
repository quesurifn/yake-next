use std::fs;
use std::path::Path;
use std::sync::Arc;

use yake_next::{load_jsonl, Config, DocumentInput, Extractor, SourceType};

const SAMPLES_DIR: &str =
    "/Users/kyle/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/yake-rust-1.0.3/src/samples";
const DATA_DIR: &str = "/Users/kyle/yake-rust/data";

fn run_side_by_side(
    label: &str,
    filename: &str,
    yake_lang: &str,
    hint: &str,
    zero_shot_ext: &Extractor,
    gbrt_ext: Option<&Extractor>,
) {
    let path = format!("{SAMPLES_DIR}/{filename}");
    let text = fs::read_to_string(&path).expect("read sample");

    let y_cfg = yake_rust::Config {
        ngrams: 3,
        ..yake_rust::Config::default()
    };
    let sw = yake_rust::StopWords::predefined(yake_lang)
        .unwrap_or_else(|| yake_rust::StopWords::custom(std::collections::HashSet::new()));
    let y_res = yake_rust::get_n_best(10, &text, &sw, &y_cfg);

    let input = DocumentInput {
        content: &text,
        is_html: false,
        source_type: SourceType::News,
        language_hint: Some(hint),
        url: None,
    };
    let yn_zs = zero_shot_ext.extract(&input);
    let yn_gb = gbrt_ext.map(|e| e.extract(&input));

    println!("\n===============================================================================================================");
    println!("SAMPLE: {} ({}, {} chars)", label, filename, text.chars().count());
    println!("===============================================================================================================");

    println!(
        "{:<3} | {:<32} | {:<32} | {:<34}",
        "#",
        "yake-rust (EN stopwords)",
        "yake-next (Zero-Shot, 0 corpus)",
        "yake-next (Pretrained GBRT+M2V)"
    );
    println!("{:-<3}-+-{:-<32}-+-{:-<32}-+-{:-<34}", "", "", "", "");
    for i in 0..10 {
        let c1 = y_res
            .get(i)
            .map(|k| format!("{} ({:.4})", truncate(&k.raw, 22), k.score))
            .unwrap_or_else(|| "-".into());
        let c2 = yn_zs
            .keyphrases
            .get(i)
            .map(|k| format!("{} (p={:.2})", truncate(&k.text, 22), k.score))
            .unwrap_or_else(|| "-".into());
        let c3 = yn_gb
            .as_ref()
            .and_then(|r| r.keyphrases.get(i))
            .map(|k| format!("{} (p={:.2})", truncate(&k.text, 24), k.score))
            .unwrap_or_else(|| "-".into());
        println!("{:<3} | {:<32} | {:<32} | {:<34}", i + 1, c1, c2, c3);
    }
}

fn run_corpus_spot_check(
    dataset_label: &str,
    jsonl_file: &str,
    doc_index: usize,
    gbrt_ext: &Extractor,
) {
    let path = format!("{DATA_DIR}/{jsonl_file}");
    if !Path::new(&path).exists() {
        return;
    }
    let raw = fs::read_to_string(&path).expect("read jsonl");
    let docs = load_jsonl(&raw).expect("parse jsonl");
    let Some(doc) = docs.get(doc_index) else {
        return;
    };

    let y_cfg = yake_rust::Config {
        ngrams: 3,
        ..yake_rust::Config::default()
    };
    let sw = yake_rust::StopWords::predefined("en").unwrap();
    let y_res: Vec<String> = yake_rust::get_n_best(8, &doc.content, &sw, &y_cfg)
        .into_iter()
        .map(|k| format!("{} ({:.3})", k.raw, k.score))
        .collect();
    let yn_res: Vec<String> = gbrt_ext
        .extract(&doc.as_input())
        .keyphrases
        .into_iter()
        .take(8)
        .map(|k| format!("{} (p={:.2})", k.text, k.score))
        .collect();

    let snippet: String = doc
        .content
        .replace('\n', " ")
        .chars()
        .take(180)
        .collect();
    println!("\n--- HELD-OUT {dataset_label} DOC #{doc_index} ({} chars) ---", doc.content.chars().count());
    println!("Snippet   : \"{snippet}...\"");
    println!("Human Gold: {:?}", doc.gold_keyphrases);
    println!("yake-rust : {:?}", y_res);
    println!("yake-next : {:?}", yn_res);
}

fn truncate(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        s.to_string()
    } else {
        format!("{}…", chars[..max_chars - 1].iter().collect::<String>())
    }
}

fn main() {
    let mut cfg = Config::default();
    cfg.top_k = 10;
    cfg.min_score = 0.03;

    let zero_shot_ext = Extractor::new(cfg.clone());

    #[cfg(feature = "model2vec")]
    let gbrt_ext: Option<Extractor> = {
        let model_id = std::env::var("MODEL2VEC_MODEL")
            .unwrap_or_else(|_| "minishlab/potion-base-8M".to_string());
        println!("Loading Model2Vec semantic embedder: {model_id} ...");
        let emb = Arc::new(
            yake_next::Model2VecEmbedder::from_pretrained(&model_id)
                .expect("load Model2Vec model from Hugging Face Hub"),
        );
        let ext = Extractor::pretrained_en(cfg.clone())
            .expect("load pretrained EN GBRT & background corpus")
            .with_embedder(emb);
        Some(ext)
    };
    #[cfg(not(feature = "model2vec"))]
    let gbrt_ext: Option<Extractor> = {
        let _ = Arc::new(());
        Extractor::pretrained_en(cfg.clone()).ok()
    };

    run_side_by_side(
        "YAKE Official Demo #1: Google acquiring Kaggle (EN)",
        "test_google.txt",
        "en",
        "eng",
        &zero_shot_ext,
        gbrt_ext.as_ref(),
    );
    run_side_by_side(
        "YAKE Official Sample #2: GitLab acquires Gitter (EN)",
        "test_gitter.txt",
        "en",
        "eng",
        &zero_shot_ext,
        gbrt_ext.as_ref(),
    );
    run_side_by_side(
        "YAKE Official Sample #3: Genius / Tech News (EN)",
        "test_genius.txt",
        "en",
        "eng",
        &zero_shot_ext,
        gbrt_ext.as_ref(),
    );

    if let Some(ref ext) = gbrt_ext {
        println!("\n===============================================================================================================");
        println!("REAL HELD-OUT PUBLIC BENCHMARK SPOT CHECKS (Unseen Test Documents + Human Gold Labels)");
        println!("===============================================================================================================");
        run_corpus_spot_check("INSPEC (Scientific Abstract)", "inspec_test.jsonl", 0, ext);
        run_corpus_spot_check("INSPEC (Scientific Abstract)", "inspec_test.jsonl", 3, ext);
        run_corpus_spot_check("KPTIMES (News Article)", "kptimes_test.jsonl", 0, ext);
        run_corpus_spot_check("KPTIMES (News Article)", "kptimes_test.jsonl", 2, ext);
        run_corpus_spot_check("OPENKP (Open Web Page)", "openkp_test.jsonl", 0, ext);
        run_corpus_spot_check("OPENKP (Open Web Page)", "openkp_test.jsonl", 4, ext);
    }
}
