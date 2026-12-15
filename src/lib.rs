//! `yake-next`: A language-agnostic, HTML-aware, corpus-informed, cross-document
//! calibrated `[0, 1]` keyphrase extractor built as a principled improvement over YAKE.
//!
//! ## Architecture
//!
//! The core design separates a **universal base text algorithm** from an **optional
//! additive HTML structure refiner** in log-odds space:
//!
//! ```text
//! z_final(k, d) = z_base(x_text) + I[has_html] * Δ_html(z_base, x_html, x_corroboration)
//! p_calibrated  = Calibrator[source_type, has_html](z_final)  ∈ [0.0, 1.0]
//! ```
//!
//! - **Same base algorithm** for structured HTML and unstructured plain text (so plain
//!   text never suffers missing-feature degradation).
//! - **HTML adds accuracy & specificity** via boilerplate stripping (`dom_smoothie`),
//!   block-boundary enforcement, and **structure-to-body corroboration** (`heading_body_corroborated`,
//!   `section_heading_aligned`, `heading_ridf_interaction`) that rejects clickbait titles
//!   and generic structural headings (`Overview`, `Conclusion`).
//! - **Language-agnostic from day 1**: Unicode UAX #29 + CJK tokenization, `(lang, source_type)`
//!   hierarchical corpus IDF/RIDF (zero hardcoded stopword lists), branching entropy &
//!   C-value boundaries, script-gated casing, and pluggable multilingual embeddings
//!   (built-in offline `CharNgramEmbedder` + optional `Model2VecEmbedder`).

pub mod corpus;
pub mod embed;
pub mod eval;
pub mod features;
pub mod html;
pub mod lang;
pub mod model;
pub mod pipeline;
pub mod pos;
pub mod tokenize;
pub mod types;

pub use corpus::{CandidateCorpusSignals, CorpusStats};
pub use embed::{CachedEmbedder, CharNgramEmbedder, Embedder, MmrCandidate};
#[cfg(feature = "model2vec")]
pub use embed::Model2VecEmbedder;
pub use eval::{evaluate_extractor, load_jsonl, score_single_doc, EvalSummary, JsonlRecord};
pub use features::{BASE_FEATURE_DIM, BASE_FEATURE_NAMES, HTML_FEATURE_DIM, HTML_FEATURE_NAMES};
pub use html::{parse_document, strip_html_naive};
pub use lang::{detect_language, LangInfo};
pub use model::{
    binary_log_loss, brier_score, expected_calibration_error, reliability_bins, CalibrationMethod,
    CalibratedRanker, GbdtConfig, GbdtFitSummary, GbdtModel, IsotonicCalibrator, LogisticConfig,
    LogisticModel, PlattCalibrator, RankerBackend, ReliabilityBin, StratifiedCalibrator,
};
pub use pipeline::{
    Extractor, FeaturizedCandidate, FeaturizedDocument, LabeledDocument, ModelKind, Trainer,
    TrainingConfig, TrainingReport,
};
pub use pos::{EnglishPosTagger, PosTag, PosTagger, TaggedToken};
pub use types::{
    Config, DocQuality, DocumentInput, ExtractionResult, Keyphrase, ParsedDocument, SourceType,
    TextBlock, YakeNextError, ZoneKind,
};
