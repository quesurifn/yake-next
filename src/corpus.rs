use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::embed::cosine_similarity;
use crate::html::parse_document;
use crate::lang::detect_language;
use crate::pos::PosTagger;
use crate::tokenize::{extract_candidates, tokenize_document};
use crate::types::{DocumentInput, SourceType};

/// Per-term statistics tracked inside a single `(language, source_type)` bucket.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TermBucketStats {
    /// Effective document frequency (f64 to support exponential time-decay).
    pub df: f64,
    /// Effective collection term frequency across documents.
    pub cf: f64,
    /// Bounded count of distinct left/right neighbor hashes observed in the corpus
    /// (language-agnostic stopword / boundary signal).
    pub left_neighbor_diversity: f64,
    pub right_neighbor_diversity: f64,
}

/// Corpus statistics for one `(language, source_type)` or `(language, global)` bucket.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CorpusBucket {
    pub doc_count: f64,
    pub total_tokens: f64,
    pub terms: HashMap<String, TermBucketStats>,
    /// Running mean document embedding ("semantic centroid") for semantic IDF.
    pub centroid: Vec<f32>,
    pub centroid_docs: f64,
}

impl CorpusBucket {
    pub fn decay(&mut self, factor: f64) {
        let f = factor.clamp(0.01, 1.0);
        self.doc_count *= f;
        self.total_tokens *= f;
        self.centroid_docs *= f;
        self.terms.retain(|_, st| {
            st.df *= f;
            st.cf *= f;
            st.left_neighbor_diversity *= f;
            st.right_neighbor_diversity *= f;
            st.df >= 0.05
        });
    }

    pub fn update_centroid(&mut self, doc_emb: &[f32]) {
        if doc_emb.is_empty() {
            return;
        }
        if self.centroid.len() != doc_emb.len() {
            self.centroid = doc_emb.to_vec();
            self.centroid_docs = 1.0;
            return;
        }
        let n = self.centroid_docs;
        let next_n = n + 1.0;
        for (c, &x) in self.centroid.iter_mut().zip(doc_emb.iter()) {
            *c = ((*c as f64 * n + x as f64) / next_n) as f32;
        }
        self.centroid_docs = next_n;
    }
}

/// Corpus signals computed for a single candidate keyphrase.
#[derive(Debug, Clone, Default)]
pub struct CandidateCorpusSignals {
    /// Smoothed IDF within `(language, source_type)` (falls back to `(language, global)`).
    pub source_idf: f64,
    /// Smoothed IDF within `(language, global)`.
    pub global_idf: f64,
    /// Residual IDF (Church & Gale 1995): actual IDF minus Poisson-expected IDF.
    /// High for bursty domain terms; near 0 or negative for stopwords & boilerplate.
    pub ridf: f64,
    /// Source specificity: positive when a term is rarer in this source type than globally
    /// (suppresses source-generic boilerplate like "click" in docs or "reply" in forums).
    pub source_specificity: f64,
    /// Corpus-level PMI for multi-word phrases.
    pub corpus_pmi: f64,
    /// Continuous language-agnostic stopword probability in `[0, 1]` derived purely
    /// from corpus DF, RIDF, and neighbor diversity (zero hardcoded stopword lists!).
    pub corpus_stopword_score: f64,
    /// Confidence in corpus stats (`1 - exp(-N / 20)`), so the model smoothly blends
    /// corpus vs local signals during cold start.
    pub corpus_confidence: f64,
    /// Distance from `(lang, source_type)` semantic centroid (`1 - cosine`), i.e. semantic IDF.
    pub semantic_centroid_distance: f64,
}

/// Hierarchical, time-decayable corpus statistics keyed by `(language, SourceType)`
/// with Dirichlet/Bayesian smoothing back to `(language, Global)`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CorpusStats {
    /// Key format: `"{lang}:{source_type}"`
    pub source_buckets: HashMap<String, CorpusBucket>,
    /// Key format: `"{lang}"`
    pub lang_buckets: HashMap<String, CorpusBucket>,
    /// Prior smoothing strength when a `(lang, source_type)` bucket has few docs.
    pub smoothing_prior_docs: f64,
}

impl CorpusStats {
    pub fn new() -> Self {
        Self {
            source_buckets: HashMap::new(),
            lang_buckets: HashMap::new(),
            smoothing_prior_docs: 12.0,
        }
    }

    /// Apply exponential decay across all buckets so rolling statistics adapt to
    /// drifting terminology and new boilerplate without re-indexing everything.
    pub fn decay_all(&mut self, factor: f64) {
        for b in self.source_buckets.values_mut() {
            b.decay(factor);
        }
        for b in self.lang_buckets.values_mut() {
            b.decay(factor);
        }
    }

    /// Prune low-DF tail terms (`df < min_df`) to produce a compact, serializable
    /// background corpus snapshot suitable for shipping with a pretrained model.
    pub fn prune_rare(&mut self, min_df: f64) {
        for b in self.source_buckets.values_mut() {
            b.terms.retain(|_, st| st.df >= min_df);
        }
        for b in self.lang_buckets.values_mut() {
            b.terms.retain(|_, st| st.df >= min_df);
        }
    }

    /// Ingest a raw document (HTML or plain text) into the `(lang, source_type)` and
    /// `(lang, global)` buckets, optionally updating the semantic centroid.
    pub fn ingest_document(
        &mut self,
        input: &DocumentInput<'_>,
        pos_tagger: Option<&dyn PosTagger>,
        doc_embedding: Option<&[f32]>,
    ) {
        let parsed = parse_document(input.content, input.is_html, input.url);
        let lang = detect_language(&parsed.body_text, input.language_hint);
        let (sentences, tok_count, _) = tokenize_document(&parsed, &lang, pos_tagger);
        if tok_count == 0 {
            return;
        }
        let candidates = extract_candidates(&parsed, &sentences, &lang);

        let src_key = bucket_key(&lang.lang_code, input.source_type);
        let lang_key = lang.lang_code.clone();

        update_bucket(
            self.source_buckets.entry(src_key).or_default(),
            &candidates,
            tok_count,
            doc_embedding,
        );
        update_bucket(
            self.lang_buckets.entry(lang_key).or_default(),
            &candidates,
            tok_count,
            doc_embedding,
        );
    }

    /// Look up language-agnostic corpus signals for a candidate in `(lang, source_type)`.
    pub fn query_candidate(
        &self,
        canonical: &str,
        tokens: &[String],
        lang_code: &str,
        source_type: SourceType,
        cand_embedding: Option<&[f32]>,
    ) -> CandidateCorpusSignals {
        let src_key = bucket_key(lang_code, source_type);
        let src_bucket = self.source_buckets.get(&src_key);
        let lang_bucket = self.lang_buckets.get(lang_code);

        let n_src = src_bucket.map(|b| b.doc_count).unwrap_or(0.0);
        let n_lang = lang_bucket.map(|b| b.doc_count).unwrap_or(0.0);

        if n_lang < 1.0 {
            // Cold-start fallback: use smooth background DF prior (for English ubiquitous
            // anaphoric nouns like "company", "platform", "service", "community") instead of
            // flat uniform IDF, while never hard-blocking them in compounds ("media company").
            let prior_df = background_df_prior(canonical, tokens, lang_code);
            let prior_idf = (1.0 / prior_df.max(1e-4)).ln().clamp(0.4, 5.5);
            let prior_ridf = if prior_df >= 0.25 {
                0.05
            } else if prior_df >= 0.10 {
                0.45
            } else {
                1.10
            };
            let prior_stop = ((prior_df - 0.30) / 0.45).clamp(0.0, 0.70);
            return CandidateCorpusSignals {
                source_idf: prior_idf,
                global_idf: prior_idf,
                ridf: prior_ridf,
                source_specificity: 0.0,
                corpus_pmi: 0.0,
                corpus_stopword_score: prior_stop,
                corpus_confidence: 0.0,
                semantic_centroid_distance: 0.5,
            };
        }

        let lang_st = lang_bucket.and_then(|b| b.terms.get(canonical));
        let src_st = src_bucket.and_then(|b| b.terms.get(canonical));

        let df_lang = lang_st.map(|s| s.df).unwrap_or(0.0);
        let cf_lang = lang_st.map(|s| s.cf).unwrap_or(0.0);

        let df_src = src_st.map(|s| s.df).unwrap_or(0.0);
        let cf_src = src_st.map(|s| s.cf).unwrap_or(0.0);

        // Smoothed global IDF blended smoothly with background prior when `n_lang` is small (< 20 docs)
        let prior_df = background_df_prior(canonical, tokens, lang_code);
        let prior_weight = 8.0;
        let blended_global_df_rate = (df_lang + prior_weight * prior_df) / (n_lang + prior_weight);
        let global_idf = (1.0 / blended_global_df_rate.max(1e-5)).ln().clamp(0.3, 8.0);

        // Hierarchically smoothed source IDF: shrinks smoothly toward global rate when n_src is small
        let m = self.smoothing_prior_docs.max(1.0);
        let smoothed_src_df_rate = (df_src + m * blended_global_df_rate) / (n_src + m);
        let source_idf = (1.0 / smoothed_src_df_rate.max(1e-6)).ln().clamp(0.0, 10.0);

        // Residual IDF (Church & Gale 1995):
        // Use source bucket when mature (>= 5 docs), else blend with lang bucket.
        let (eff_n, eff_df, eff_cf) = if n_src >= 5.0 {
            (n_src, df_src.max(0.5), cf_src.max(0.5))
        } else {
            (n_lang, df_lang.max(0.5), cf_lang.max(0.5))
        };
        let ridf = compute_ridf(eff_n, eff_df, eff_cf);

        // Source specificity: negative when a term is much more ubiquitous in this source
        // than globally (e.g. "install", "example" in Docs, "posted" in Forum).
        let source_specificity = (source_idf - global_idf).clamp(-4.0, 4.0);

        // Corpus-level PMI for multi-word phrases
        let corpus_pmi = if tokens.len() > 1 {
            let bucket = if n_src >= 5.0 {
                src_bucket.unwrap()
            } else {
                lang_bucket.unwrap()
            };
            compute_corpus_pmi(canonical, tokens, bucket)
        } else {
            0.0
        };

        // Language-agnostic corpus stopword score:
        // Evaluate BOTH the phrase itself AND its constituent boundary tokens (first/last word)
        // so phrases starting/ending with function words ("of the model", "in this section")
        // are penalized automatically without any hardcoded stopword list!
        let self_stop = term_stopword_score(eff_n, eff_df, eff_cf, src_st.or(lang_st));
        let edge_stop = if tokens.len() > 1 {
            let first = single_token_stop_score(&tokens[0], src_bucket, lang_bucket);
            let last = single_token_stop_score(tokens.last().unwrap(), src_bucket, lang_bucket);
            first.max(last)
        } else {
            0.0
        };
        let corpus_stopword_score = (self_stop.max(0.85 * edge_stop)).clamp(0.0, 1.0);

        let corpus_confidence = 1.0 - (-n_lang / 15.0).exp();

        // Semantic centroid distance ("semantic IDF")
        let semantic_centroid_distance = match cand_embedding {
            Some(emb) => {
                let centroid = src_bucket
                    .filter(|b| b.centroid_docs >= 3.0 && b.centroid.len() == emb.len())
                    .map(|b| b.centroid.as_slice())
                    .or_else(|| {
                        lang_bucket
                            .filter(|b| b.centroid_docs >= 2.0 && b.centroid.len() == emb.len())
                            .map(|b| b.centroid.as_slice())
                    });
                match centroid {
                    Some(c) => (1.0 - cosine_similarity(emb, c)).clamp(0.0, 2.0),
                    None => 0.5,
                }
            }
            None => 0.5,
        };

        CandidateCorpusSignals {
            source_idf,
            global_idf,
            ridf,
            source_specificity,
            corpus_pmi,
            corpus_stopword_score,
            corpus_confidence,
            semantic_centroid_distance,
        }
    }

    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn to_json_compact(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Load the shipped multi-domain English empirical background corpus statistics built
    /// from Inspec (Academic), KPTimes (News), and OpenKP (Open Web), pruned to compact size.
    pub fn pretrained_en() -> Result<Self, serde_json::Error> {
        const JSON: &str = include_str!("../models/en_corpus_bg.json");
        Self::from_json(JSON)
    }
}

/// Smooth background document-frequency prior for English cold start (0..20 docs).
///
/// Unlike a stopword list (which binary-deletes words), a DF prior continuously
/// assigns lower IDF to ubiquitous anaphoric/category nouns (`company`, `platform`,
/// `service`, `community`, `website`, `staff`) while allowing specific multi-word
/// compounds (`media company`, `Google Cloud Platform`, `data science`) to score high.
/// Automatically fades out as real `CorpusStats` documents are ingested.
fn background_df_prior(canonical: &str, tokens: &[String], lang_code: &str) -> f64 {
    if !matches!(lang_code, "eng" | "en" | "und") {
        return 0.04;
    }
    if tokens.len() == 1 {
        return english_unigram_df_prior(canonical);
    }
    // Multi-word phrases are much rarer than their constituent unigrams unless ALL words are generic
    let all_generic = tokens.iter().all(|t| english_unigram_df_prior(t) >= 0.25);
    if all_generic {
        0.14
    } else {
        0.02
    }
}

fn english_unigram_df_prior(tok: &str) -> f64 {
    // Tier 1: Ultra-ubiquitous anaphoric & meta-discourse nouns (df_rate ~ 0.45–0.60)
    if matches!(
        tok,
        "company"
            | "service"
            | "platform"
            | "system"
            | "product"
            | "business"
            | "industry"
            | "market"
            | "world"
            | "user"
            | "team"
            | "group"
            | "staff"
            | "employee"
            | "member"
            | "person"
            | "work"
            | "project"
            | "plan"
            | "change"
            | "move"
            | "step"
            | "effort"
            | "focus"
            | "emphasis"
            | "priority"
            | "decision"
            | "resource"
            | "role"
            | "model"
            | "format"
            | "feature"
            | "tool"
            | "option"
            | "issue"
            | "problem"
            | "result"
            | "report"
            | "post"
            | "article"
            | "story"
            | "interview"
            | "page"
            | "site"
            | "website"
            | "homepage"
            | "app"
            | "version"
            | "update"
            | "level"
            | "point"
            | "area"
            | "line"
            | "space"
            | "place"
            | "location"
            | "state"
            | "end"
            | "start"
            | "history"
            | "origin"
            | "series"
            | "bunch"
            | "mix"
            | "craft"
            | "promise"
            | "timeline"
            | "knowledge"
            | "information"
            | "content"
            | "community"
            | "audience"
            | "contributor"
            | "competitor"
            | "investor"
            | "partner"
            | "partnership"
            | "customer"
            | "client"
            | "developer"
            | "engineer"
            | "founder"
            | "co-founder"
            | "cofounder"
            | "ceo"
            | "spokesperson"
            | "deal"
            | "transaction"
            | "acquisition"
            | "announcement"
            | "alternative"
            | "edition"
            | "email"
            | "phone"
            | "message"
            | "question"
            | "answer"
            | "conversation"
            | "comment"
            | "note"
            | "cost"
            | "value"
            | "rate"
            | "growth"
            | "size"
            | "limit"
            | "power"
            | "ability"
            | "difficulty"
            | "recognition"
            | "favor"
            | "account"
            | "access"
            | "support"
            | "guide"
            | "overview"
            | "introduction"
            | "conclusion"
            | "summary"
            | "section"
            | "documentation"
    ) {
        return 0.52;
    }

    // Tier 2: Moderately common general nouns (df_rate ~ 0.18–0.25)
    if matches!(
        tok,
        "data"
            | "code"
            | "software"
            | "technology"
            | "internet"
            | "network"
            | "server"
            | "memory"
            | "performance"
            | "security"
            | "startup"
            | "enterprise"
            | "organization"
            | "department"
            | "management"
            | "strategy"
            | "research"
            | "analysis"
            | "design"
            | "architecture"
            | "process"
            | "method"
            | "approach"
            | "solution"
            | "application"
            | "environment"
            | "infrastructure"
            | "integration"
            | "communication"
            | "collaboration"
            | "competition"
            | "science"
            | "learning"
            | "media"
            | "video"
            | "music"
            | "song"
            | "artist"
            | "profile"
            | "headline"
            | "advertising"
            | "sale"
            | "revenue"
            | "funding"
            | "capital"
            | "share"
            | "price"
            | "order"
            | "request"
            | "response"
            | "error"
            | "bug"
            | "test"
            | "benchmark"
            | "metric"
            | "traffic"
            | "latency"
            | "throughput"
            | "storage"
            | "database"
            | "cluster"
            | "node"
            | "container"
            | "cloud"
    ) {
        return 0.20;
    }

    // Rare / domain-specific / proper-noun default (high IDF!)
    0.025
}

fn bucket_key(lang_code: &str, source_type: SourceType) -> String {
    format!("{}:{}", lang_code, source_type.as_str())
}

fn update_bucket(
    bucket: &mut CorpusBucket,
    candidates: &HashMap<String, crate::tokenize::CandidateStats>,
    tok_count: usize,
    doc_embedding: Option<&[f32]>,
) {
    bucket.doc_count += 1.0;
    bucket.total_tokens += tok_count as f64;
    if let Some(emb) = doc_embedding {
        bucket.update_centroid(emb);
    }

    let mut seen_terms: HashSet<&str> = HashSet::with_capacity(candidates.len());
    for (key, cand) in candidates {
        if seen_terms.insert(key.as_str()) {
            let entry = bucket.terms.entry(key.clone()).or_default();
            entry.df += 1.0;
            entry.cf += cand.total_tf as f64;
            entry.left_neighbor_diversity += cand.left_neighbors.len() as f64;
            entry.right_neighbor_diversity += cand.right_neighbors.len() as f64;
        }
    }
}

/// Residual IDF (Church & Gale 1995):
/// `RIDF = IDF_actual - IDF_poisson`
/// where `IDF_actual = -log2(df / N)` and `IDF_poisson = -log2(1 - exp(-cf / N))`.
pub fn compute_ridf(n_docs: f64, df: f64, cf: f64) -> f64 {
    if n_docs <= 1.0 || df <= 0.0 || cf <= 0.0 {
        return 0.0;
    }
    let df_rate = (df / n_docs).clamp(1e-9, 1.0);
    let lambda = (cf / n_docs).max(1e-9);
    let poisson_df_rate = (1.0 - (-lambda).exp()).clamp(1e-9, 1.0);
    let actual_idf = -df_rate.log2();
    let expected_idf = -poisson_df_rate.log2();
    (actual_idf - expected_idf).clamp(-2.0, 6.0)
}

fn compute_corpus_pmi(canonical: &str, tokens: &[String], bucket: &CorpusBucket) -> f64 {
    let total = bucket.total_tokens.max(1.0);
    let phrase_cf = bucket.terms.get(canonical).map(|s| s.cf).unwrap_or(0.5);
    let p_phrase = (phrase_cf + 0.25) / total;
    let mut denom = 1.0;
    for tok in tokens {
        let c = bucket.terms.get(tok).map(|s| s.cf).unwrap_or(0.5);
        denom *= ((c + 0.25) / total).max(1e-9);
    }
    let raw = (p_phrase / denom.max(1e-12)).max(1e-9).ln();
    let norm = (tokens.len() - 1).max(1) as f64;
    (raw / norm).clamp(-5.0, 12.0)
}

fn single_token_stop_score(
    tok: &str,
    src_bucket: Option<&CorpusBucket>,
    lang_bucket: Option<&CorpusBucket>,
) -> f64 {
    let src_s = src_bucket
        .filter(|b| b.doc_count >= 4.0)
        .and_then(|b| b.terms.get(tok).map(|st| term_stopword_score(b.doc_count, st.df, st.cf, Some(st))))
        .unwrap_or(0.0);
    let lang_s = lang_bucket
        .filter(|b| b.doc_count >= 4.0)
        .and_then(|b| b.terms.get(tok).map(|st| term_stopword_score(b.doc_count, st.df, st.cf, Some(st))))
        .unwrap_or(0.0);
    src_s.max(lang_s)
}

/// Smooth language-agnostic stopword likelihood in `[0, 1]`:
/// High when a term appears in a large fraction of documents AND exhibits low
/// burstiness (low RIDF) AND appears next to many distinct neighbors.
fn term_stopword_score(
    n_docs: f64,
    df: f64,
    cf: f64,
    stats: Option<&TermBucketStats>,
) -> f64 {
    if n_docs < 3.0 || df <= 0.0 {
        return 0.0;
    }
    let df_ratio = (df / n_docs).clamp(0.0, 1.0);
    let ridf = compute_ridf(n_docs, df, cf);
    // High DF ratio (> 0.35) pushes stopword score toward 1, tempered if RIDF is surprisingly high
    let df_signal = ((df_ratio - 0.22) / 0.45).clamp(0.0, 1.0);
    let low_burst_signal = ((0.65 - ridf) / 0.85).clamp(0.0, 1.0);
    let neighbor_signal = match stats {
        Some(st) if st.df > 0.0 => {
            let avg_nbrs = 0.5 * (st.left_neighbor_diversity + st.right_neighbor_diversity) / st.df;
            ((avg_nbrs - 1.5) / 4.0).clamp(0.0, 1.0)
        }
        _ => 0.5,
    };
    (0.55 * df_signal + 0.30 * (df_signal * low_burst_signal) + 0.15 * (df_signal * neighbor_signal))
        .clamp(0.0, 1.0)
}
