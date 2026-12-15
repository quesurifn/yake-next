use crate::corpus::CandidateCorpusSignals;
use crate::lang::LangInfo;
use crate::tokenize::CandidateStats;
use crate::types::{DocQuality, SourceType};

/// Number of text-universal base features shared identically across structured HTML
/// and unstructured plain text.
pub const BASE_FEATURE_DIM: usize = 30;

/// Number of residual HTML structural + structure-body corroboration features
/// applied *only* as an additive refinement when explicit structure is present.
pub const HTML_FEATURE_DIM: usize = 15;

pub const BASE_FEATURE_NAMES: [&str; BASE_FEATURE_DIM] = [
    "tf_norm",
    "rel_zscore_tf",
    "sentence_spread",
    "local_context_focus",
    "left_branching_entropy",
    "right_branching_entropy",
    "independent_tf_ratio",
    "c_value",
    "in_doc_pmi",
    "cooccurrence_pagerank",
    "lead_body_corroborated",
    "propn_ratio",
    "is_technical",
    "script_gated_casing",
    "source_idf",
    "ridf",
    "source_specificity",
    "corpus_pmi",
    "effective_stopword_score",
    "corpus_confidence",
    "sim_doc",
    "max_section_sim",
    "mean_section_sim",
    "mde_masked_shift",
    "centroid_distance",
    "rel_zscore_sim",
    "doc_len_log",
    "lexical_entropy",
    "lang_confidence",
    "is_maximal_np",
];

pub const HTML_FEATURE_NAMES: [&str; HTML_FEATURE_DIM] = [
    "base_margin",
    "in_title",
    "in_meta_desc",
    "in_h1",
    "in_h2",
    "in_h3",
    "in_emphasis",
    "in_anchor",
    "heading_body_corroborated",
    "section_heading_aligned",
    "heading_ridf_interaction",
    "sim_title_h1",
    "heading_body_sim",
    "boilerplate_ratio",
    "has_meta_and_h1",
];

/// Full feature bundle for a single candidate:
/// - `base`: strictly text-universal signals (works identically on plain text & HTML).
/// - `html`: structural + heading-body corroboration signals (used only when structured).
#[derive(Debug, Clone)]
pub struct CandidateFeatures {
    pub base: [f64; BASE_FEATURE_DIM],
    pub html: [f64; HTML_FEATURE_DIM],
    pub has_structure: bool,
}

/// Embedding similarities precomputed for a candidate.
#[derive(Debug, Clone, Default)]
pub struct SemanticSignals {
    pub sim_doc: f64,
    pub sim_title_h1: f64,
    pub max_section_sim: f64,
    pub mean_section_sim: f64,
    pub mde_masked_shift: f64,
}

/// Document-wide summary statistics needed to compute within-document relative features
/// (e.g., YAKE-retained normalized TF z-score and within-doc semantic z-score).
#[derive(Debug, Clone, Default)]
pub struct DocDistributionStats {
    pub mean_tf: f64,
    pub std_tf: f64,
    pub mean_sim_doc: f64,
    pub std_sim_doc: f64,
    pub total_blocks: usize,
    pub total_tokens: usize,
}

impl DocDistributionStats {
    pub fn from_candidates(
        cands: &[&CandidateStats],
        sims: &[f64],
        total_blocks: usize,
        total_tokens: usize,
    ) -> Self {
        let n = cands.len().max(1) as f64;
        let mean_tf = cands.iter().map(|c| c.total_tf as f64).sum::<f64>() / n;
        let var_tf = cands
            .iter()
            .map(|c| {
                let d = c.total_tf as f64 - mean_tf;
                d * d
            })
            .sum::<f64>()
            / n;
        let std_tf = var_tf.sqrt().max(0.5);

        let mean_sim = if sims.is_empty() {
            0.0
        } else {
            sims.iter().sum::<f64>() / sims.len() as f64
        };
        let var_sim = if sims.is_empty() {
            0.01
        } else {
            sims.iter()
                .map(|&s| {
                    let d = s - mean_sim;
                    d * d
                })
                .sum::<f64>()
                / sims.len() as f64
        };
        let std_sim = var_sim.sqrt().max(0.05);

        Self {
            mean_tf,
            std_tf,
            mean_sim_doc: mean_sim,
            std_sim_doc: std_sim,
            total_blocks: total_blocks.max(1),
            total_tokens: total_tokens.max(1),
        }
    }
}

/// Build the strictly separated `[BaseFeatures]` + `[HtmlRefinerFeatures]` vectors.
#[allow(clippy::too_many_arguments)]
pub fn build_features(
    cand: &CandidateStats,
    corpus: &CandidateCorpusSignals,
    sem: &SemanticSignals,
    dist: &DocDistributionStats,
    quality: &DocQuality,
    lang: &LangInfo,
    source_type: SourceType,
) -> CandidateFeatures {
    let tf = cand.total_tf as f64;
    let tf_norm = (1.0 + tf).ln() / (1.0 + (dist.total_tokens as f64).ln());
    let rel_zscore_tf = ((tf - dist.mean_tf) / dist.std_tf).clamp(-3.0, 5.0);
    // Use sentence dispersion (dist.total_blocks holds total_sentences!) so 1-paragraph
    // news articles get real cross-sentence dispersion just like multi-section HTML.
    let sentence_spread = (cand.sentences.len() as f64 / dist.total_blocks as f64).clamp(0.0, 1.0);
    let local_context_focus = cand.local_context_focus();
    let left_be = cand.left_branching_entropy().min(6.0);
    let right_be = cand.right_branching_entropy().min(6.0);
    let independent_tf_ratio = cand.independent_tf_ratio();

    // Script-gated casing: strictly 0.0 for caseless scripts (CJK, Arabic, etc.)
    // and reduced for languages that capitalize all nouns (German).
    let script_gated_casing = if !lang.has_case {
        0.0
    } else if lang.capitalizes_all_nouns {
        (cand.acronym_count as f64 / tf.max(1.0)).clamp(0.0, 1.0)
    } else {
        ((cand.mid_sentence_cap_count as f64 + 1.5 * cand.acronym_count as f64) / tf.max(1.0))
            .clamp(0.0, 1.5)
    };

    let rel_zscore_sim = ((sem.sim_doc - dist.mean_sim_doc) / dist.std_sim_doc).clamp(-3.0, 5.0);
    let effective_stop = corpus
        .corpus_stopword_score
        .max(cand.local_stopword_likelihood);
    let _ = source_type;

    let first_sent_ratio =
        (cand.first_sentence_index as f64 / dist.total_blocks as f64).clamp(0.0, 1.0);
    // Unified lead salience: 1.0 when introduced in the lead AND echoed later;
    // gentle early-mention decay (max 0.45) to break ties among 1-occurrence entities
    // (e.g. `San Francisco` in sentence 3 vs `Khosla Ventures` in the final sentence)
    // without crushing recurring late-document topics like YAKE's multiplicative T_Pos.
    let lead_salience = if cand.lead_body_corroborated {
        1.0
    } else {
        0.45 * (1.0 - first_sent_ratio)
    };

    let base = [
        tf_norm,
        rel_zscore_tf,
        sentence_spread,
        local_context_focus,
        left_be,
        right_be,
        independent_tf_ratio,
        cand.c_value,
        cand.in_doc_pmi,
        cand.cooccurrence_pagerank,
        lead_salience,
        cand.propn_ratio,
        if cand.is_technical { 1.0 } else { 0.0 },
        script_gated_casing,
        corpus.source_idf,
        corpus.ridf,
        corpus.source_specificity,
        corpus.corpus_pmi,
        effective_stop,
        corpus.corpus_confidence,
        sem.sim_doc,
        sem.max_section_sim,
        sem.mean_section_sim,
        sem.mde_masked_shift,
        corpus.semantic_centroid_distance,
        rel_zscore_sim,
        (quality.main_char_len as f64).ln_1p(),
        quality.lexical_entropy,
        lang.confidence,
        if cand.is_maximal_np { 1.0 } else { 0.0 },
    ];

    // Structural + Structure-Body Corroboration features (base_margin slot [0] is filled at inference/training time)
    let in_heading = cand.in_any_heading();
    let heading_body_corroborated = if cand.heading_body_corroborated() {
        1.0
    } else {
        0.0
    };
    let section_heading_aligned = if cand.section_heading_aligned() {
        1.0
    } else {
        0.0
    };
    // Key interaction signal: distinguishes real topical headings from generic structural
    // labels ("Overview", "Conclusion", "Getting Started") which have low RIDF!
    let heading_ridf_interaction = if in_heading {
        corpus.ridf.max(0.0) * (1.0 - corpus.corpus_stopword_score)
    } else {
        0.0
    };
    // Key clickbait-rejection signal: if a phrase is in a heading, does it semantically
    // align with the body blocks even when paraphrased?
    let heading_body_sim = if in_heading { sem.max_section_sim } else { 0.0 };

    let html = [
        0.0, // slot 0: populated with `base_margin` before calling HTML residual refiner
        if cand.in_title { 1.0 } else { 0.0 },
        if cand.in_meta_desc { 1.0 } else { 0.0 },
        if cand.in_h1 { 1.0 } else { 0.0 },
        if cand.in_h2 { 1.0 } else { 0.0 },
        if cand.in_h3 { 1.0 } else { 0.0 },
        if cand.in_emphasis { 1.0 } else { 0.0 },
        if cand.in_anchor { 1.0 } else { 0.0 },
        heading_body_corroborated,
        section_heading_aligned,
        heading_ridf_interaction,
        sem.sim_title_h1,
        heading_body_sim,
        quality.boilerplate_ratio,
        if cand.in_meta_desc && (cand.in_title || cand.in_h1) {
            1.0
        } else {
            0.0
        },
    ];

    CandidateFeatures {
        base,
        html,
        has_structure: quality.has_explicit_structure,
    }
}
