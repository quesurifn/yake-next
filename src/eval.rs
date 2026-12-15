use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::model::{binary_log_loss, brier_score, expected_calibration_error};
use crate::pipeline::{normalize_gold_set, normalize_match_key, Extractor, LabeledDocument};
use crate::types::SourceType;

/// Standard JSONL schema compatible with OpenKP, Inspec, KPTimes, KP20k, and custom
/// LLM-silver-labeled HTML/text corpora.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonlRecord {
    pub content: String,
    #[serde(default)]
    pub is_html: bool,
    #[serde(default = "default_source")]
    pub source_type: SourceType,
    #[serde(default)]
    pub language_hint: Option<String>,
    #[serde(default)]
    pub keyphrases: Vec<String>,
}

fn default_source() -> SourceType {
    SourceType::Generic
}

/// Parse a JSONL string (one JSON object per line) into [`LabeledDocument`] records.
pub fn load_jsonl(jsonl: &str) -> Result<Vec<LabeledDocument>, serde_json::Error> {
    let mut docs = Vec::new();
    for line in jsonl.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: JsonlRecord = serde_json::from_str(trimmed)?;
        docs.push(LabeledDocument {
            content: rec.content,
            is_html: rec.is_html,
            source_type: rec.source_type,
            language_hint: rec.language_hint,
            gold_keyphrases: rec.keyphrases,
        });
    }
    Ok(docs)
}

/// Aggregated ranking + calibration + abstention metrics across a test set.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EvalSummary {
    pub num_content_docs: usize,
    pub num_junk_docs: usize,
    pub precision_at_5: f64,
    pub recall_at_5: f64,
    pub f1_at_5: f64,
    pub precision_at_10: f64,
    pub recall_at_10: f64,
    pub f1_at_10: f64,
    pub ndcg_at_10: f64,
    pub mrr: f64,
    /// Fraction of junk/empty-gold pages where the extractor correctly abstained (returned `[]`).
    pub junk_abstention_rate: f64,
    /// Mean top-1 score on real content docs vs mean top-1 score on junk docs (measures cross-doc calibration!).
    pub mean_content_top1_score: f64,
    pub mean_junk_top1_score: f64,
    /// Probability calibration metrics over all scored candidates.
    pub ece: f64,
    pub brier: f64,
    pub log_loss: f64,
    pub avg_latency_ms: f64,
}

/// Match predicted phrase against gold set (allowing exact normalized match OR minor plural/variant match).
pub fn is_hit(pred: &str, merged_variants: &[String], gold: &HashSet<String>) -> bool {
    let p = normalize_match_key(pred);
    if gold.contains(&p) {
        return true;
    }
    for v in merged_variants {
        if gold.contains(&normalize_match_key(v)) {
            return true;
        }
    }
    // Lightweight singular/plural match for fair evaluation across both YAKE and yake-next
    if let Some(stem) = p.strip_suffix('s') {
        if stem.len() >= 3 && gold.contains(stem) {
            return true;
        }
    }
    if gold.contains(&format!("{}s", p)) {
        return true;
    }
    false
}

/// Evaluate ranked keyphrase predictions `(text, merged_variants, score)` against a gold set.
pub fn score_single_doc(
    preds: &[(String, Vec<String>, f64)],
    gold_phrases: &[String],
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    let gold = normalize_gold_set(gold_phrases);
    if gold.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }

    let mut matched_gold_5: HashSet<String> = HashSet::new();
    let mut matched_gold_10: HashSet<String> = HashSet::new();
    let mut hits_5 = 0usize;
    let mut hits_10 = 0usize;
    let mut dcg_10 = 0.0f64;
    let mut mrr = 0.0f64;

    for (rank, (text, variants, _)) in preds.iter().take(10).enumerate() {
        if let Some(matched_key) = find_matched_gold(text, variants, &gold) {
            if !matched_gold_10.contains(&matched_key) {
                matched_gold_10.insert(matched_key.clone());
                hits_10 += 1;
                dcg_10 += 1.0 / ((rank as f64) + 2.0).log2();
                if mrr == 0.0 {
                    mrr = 1.0 / (rank as f64 + 1.0);
                }
                if rank < 5 {
                    matched_gold_5.insert(matched_key);
                    hits_5 += 1;
                }
            }
        }
    }

    let k5 = preds.len().min(5).max(1) as f64;
    let k10 = preds.len().min(10).max(1) as f64;
    let g = gold.len() as f64;

    let p5 = hits_5 as f64 / k5;
    let r5 = hits_5 as f64 / g;
    let f1_5 = if p5 + r5 > 0.0 {
        2.0 * p5 * r5 / (p5 + r5)
    } else {
        0.0
    };

    let p10 = hits_10 as f64 / k10;
    let r10 = hits_10 as f64 / g;
    let f1_10 = if p10 + r10 > 0.0 {
        2.0 * p10 * r10 / (p10 + r10)
    } else {
        0.0
    };

    let ideal_hits = gold.len().min(10);
    let idcg_10: f64 = (0..ideal_hits)
        .map(|i| 1.0 / ((i as f64) + 2.0).log2())
        .sum();
    let ndcg_10 = if idcg_10 > 0.0 { dcg_10 / idcg_10 } else { 0.0 };

    (p5, r5, f1_5, p10, r10, f1_10, ndcg_10, mrr)
}

fn find_matched_gold(
    pred: &str,
    merged_variants: &[String],
    gold: &HashSet<String>,
) -> Option<String> {
    let p = normalize_match_key(pred);
    if gold.contains(&p) {
        return Some(p);
    }
    for v in merged_variants {
        let vn = normalize_match_key(v);
        if gold.contains(&vn) {
            return Some(vn);
        }
    }
    if let Some(stem) = p.strip_suffix('s') {
        if stem.len() >= 3 && gold.contains(stem) {
            return Some(stem.to_string());
        }
    }
    let plural = format!("{}s", p);
    if gold.contains(&plural) {
        return Some(plural);
    }
    None
}

/// Evaluate an [`Extractor`] across a labeled test set (including both content docs and junk docs).
pub fn evaluate_extractor(
    extractor: &Extractor,
    docs: &[LabeledDocument],
    use_html_refiner: bool,
) -> EvalSummary {
    let mut sum_p5 = 0.0;
    let mut sum_r5 = 0.0;
    let mut sum_f1_5 = 0.0;
    let mut sum_p10 = 0.0;
    let mut sum_r10 = 0.0;
    let mut sum_f1_10 = 0.0;
    let mut sum_ndcg10 = 0.0;
    let mut sum_mrr = 0.0;

    let mut content_docs = 0usize;
    let mut junk_docs = 0usize;
    let mut junk_abstained = 0usize;
    let mut sum_content_top1 = 0.0;
    let mut sum_junk_top1 = 0.0;

    let mut all_probs = Vec::new();
    let mut all_labels = Vec::new();

    let mut total_extract_ms = 0.0f64;

    for doc in docs {
        let input = doc.as_input();
        let t0 = std::time::Instant::now();
        let res = if use_html_refiner {
            extractor.extract(&input)
        } else {
            extractor.extract_base_only(&input)
        };
        total_extract_ms += t0.elapsed().as_secs_f64() * 1000.0;

        // Gather all candidate probabilities (unfiltered by min_score) outside extraction timer for true ECE/Brier
        let fdoc = extractor.featurize_document(&input);
        let gold_set = normalize_gold_set(&doc.gold_keyphrases);
        let mut max_raw_prob = 0.0f64;
        for fc in &fdoc.candidates {
            let (p, _) = extractor.ranker.predict_score(
                &fc.features.base,
                &fc.features.html,
                fc.features.has_structure,
                doc.source_type,
                use_html_refiner,
            );
            if p > max_raw_prob {
                max_raw_prob = p;
            }
            let y = if is_hit(&fc.stats.display, &fc.stats.merged_variants, &gold_set) {
                1.0
            } else {
                0.0
            };
            all_probs.push(p);
            all_labels.push(y);
        }

        if doc.gold_keyphrases.is_empty() {
            junk_docs += 1;
            if res.keyphrases.is_empty() {
                junk_abstained += 1;
            }
            sum_junk_top1 += max_raw_prob;
        } else {
            content_docs += 1;
            sum_content_top1 += max_raw_prob;
            let preds: Vec<(String, Vec<String>, f64)> = res
                .keyphrases
                .iter()
                .map(|k| (k.text.clone(), k.merged_variants.clone(), k.score))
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
    }

    let elapsed_ms = total_extract_ms;
    let c = content_docs.max(1) as f64;
    let j = junk_docs.max(1) as f64;
    let total_docs = (content_docs + junk_docs).max(1) as f64;

    EvalSummary {
        num_content_docs: content_docs,
        num_junk_docs: junk_docs,
        precision_at_5: sum_p5 / c,
        recall_at_5: sum_r5 / c,
        f1_at_5: sum_f1_5 / c,
        precision_at_10: sum_p10 / c,
        recall_at_10: sum_r10 / c,
        f1_at_10: sum_f1_10 / c,
        ndcg_at_10: sum_ndcg10 / c,
        mrr: sum_mrr / c,
        junk_abstention_rate: if junk_docs > 0 {
            junk_abstained as f64 / j
        } else {
            0.0
        },
        mean_content_top1_score: sum_content_top1 / c,
        mean_junk_top1_score: if junk_docs > 0 {
            sum_junk_top1 / j
        } else {
            0.0
        },
        ece: expected_calibration_error(&all_probs, &all_labels, 10),
        brier: brier_score(&all_probs, &all_labels),
        log_loss: binary_log_loss(&all_probs, &all_labels),
        avg_latency_ms: elapsed_ms / total_docs,
    }
}
