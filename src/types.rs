use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Coarse source category used to condition corpus statistics, structural zone
/// reliability, and post-hoc probability calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceType {
    News,
    Docs,
    Blog,
    Forum,
    Product,
    Academic,
    Chat,
    Generic,
}

impl SourceType {
    pub const ALL: [SourceType; 8] = [
        SourceType::News,
        SourceType::Docs,
        SourceType::Blog,
        SourceType::Forum,
        SourceType::Product,
        SourceType::Academic,
        SourceType::Chat,
        SourceType::Generic,
    ];

    pub fn index(self) -> usize {
        match self {
            SourceType::News => 0,
            SourceType::Docs => 1,
            SourceType::Blog => 2,
            SourceType::Forum => 3,
            SourceType::Product => 4,
            SourceType::Academic => 5,
            SourceType::Chat => 6,
            SourceType::Generic => 7,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            SourceType::News => "news",
            SourceType::Docs => "docs",
            SourceType::Blog => "blog",
            SourceType::Forum => "forum",
            SourceType::Product => "product",
            SourceType::Academic => "academic",
            SourceType::Chat => "chat",
            SourceType::Generic => "generic",
        }
    }
}

/// Structural zone within a parsed document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ZoneKind {
    Title,
    MetaDescription,
    H1,
    H2,
    H3,
    Emphasis,
    Anchor,
    Body,
}

/// A single contiguous block of text extracted from a structural zone.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextBlock {
    pub zone: ZoneKind,
    pub text: String,
    pub block_index: usize,
    /// Section ID linking a heading (`H1`/`H2`/`H3`) to the body blocks underneath it.
    pub section_id: usize,
}

/// Document-level quality indicators used for abstention and cross-doc calibration.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DocQuality {
    pub is_html: bool,
    pub has_explicit_structure: bool,
    pub raw_char_len: usize,
    pub main_char_len: usize,
    pub boilerplate_ratio: f64,
    pub block_count: usize,
    pub section_count: usize,
    pub token_count: usize,
    pub lexical_entropy: f64,
}

/// Parsed document separated into boilerplate-free structural blocks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedDocument {
    pub blocks: Vec<TextBlock>,
    pub title_text: String,
    pub body_text: String,
    pub quality: DocQuality,
}

/// Input document to the extractor.
#[derive(Debug, Clone)]
pub struct DocumentInput<'a> {
    /// Raw HTML or plain text.
    pub content: &'a str,
    /// Whether `content` should be parsed as HTML. If `false`, treated as plain text.
    pub is_html: bool,
    /// Source category for corpus conditioning and calibration.
    pub source_type: SourceType,
    /// Optional explicit ISO 639-3 language override (e.g. `"eng"`, `"deu"`, `"jpn"`).
    /// When `None`, language and script are detected automatically.
    pub language_hint: Option<&'a str>,
    /// Optional URL (used by Readability for relative link resolution).
    pub url: Option<&'a str>,
}

impl<'a> DocumentInput<'a> {
    pub fn html(content: &'a str, source_type: SourceType) -> Self {
        Self {
            content,
            is_html: true,
            source_type,
            language_hint: None,
            url: None,
        }
    }

    pub fn plain_text(content: &'a str, source_type: SourceType) -> Self {
        Self {
            content,
            is_html: false,
            source_type,
            language_hint: None,
            url: None,
        }
    }
}

/// A single extracted keyphrase with a cross-document calibrated `[0, 1]` score.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Keyphrase {
    /// Clean display surface form preserved from the document.
    pub text: String,
    /// Canonical normalized matching key.
    pub canonical: String,
    /// Calibrated probability in `[0.0, 1.0]` representing P(relevant keyphrase | doc).
    /// Comparable across documents and source types.
    pub score: f64,
    /// Uncalibrated raw model margin (log-odds) prior to calibration.
    pub raw_margin: f64,
    /// Variants/synonyms/acronyms merged into this keyphrase during semantic pooling.
    pub merged_variants: Vec<String>,
    /// Number of occurrences across the document (including merged variants).
    pub count: usize,
}

/// Complete extraction output including detected metadata and abstention info.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractionResult {
    pub keyphrases: Vec<Keyphrase>,
    pub language: String,
    pub language_confidence: f64,
    pub script: String,
    pub quality: DocQuality,
}

/// Extractor configuration.
///
/// Notice that `max_ngram` is intentionally **not** exposed: phrase length is
/// determined syntactically via POS Noun-Phrase Chunking (up to an internal
/// ceiling of 4 words) combined with head-noun decomposition and independent
/// frequency scoring, so 1-, 2-, 3-, and 4-word keyphrases naturally coexist.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    /// Maximum number of keyphrases returned.
    pub top_k: usize,
    /// Minimum calibrated probability `[0, 1]` required to return a keyphrase.
    /// Candidates below this threshold are filtered out (enabling abstention on junk pages).
    pub min_score: f64,
    /// Maximum number of candidates forwarded to embedding & model scoring.
    pub max_candidates: usize,
    /// Embedding cosine similarity threshold for merging morphological/synonym variants.
    pub merge_similarity_threshold: f64,
    /// MMR diversity trade-off in `[0.0, 1.0]`: 1.0 = pure relevance, 0.0 = pure diversity.
    pub mmr_lambda: f64,
    /// Minimum characters in a document before abstaining early.
    pub min_doc_chars: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            top_k: 10,
            min_score: 0.18,
            max_candidates: 120,
            merge_similarity_threshold: 0.85,
            mmr_lambda: 0.78,
            min_doc_chars: 25,
        }
    }
}

#[derive(Debug, Error)]
pub enum YakeNextError {
    #[error("training error: {0}")]
    Training(String),
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("embedding error: {0}")]
    Embedding(String),
}
