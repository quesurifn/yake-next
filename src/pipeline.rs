use std::collections::HashSet;
use std::sync::Arc;

use crate::corpus::CorpusStats;
use crate::embed::{
    cosine_similarity, masked_doc_shift, pool_semantic_variants, select_mmr, CachedEmbedder,
    CharNgramEmbedder, Embedder, MmrCandidate,
};
use crate::features::{
    build_features, CandidateFeatures, DocDistributionStats, SemanticSignals, BASE_FEATURE_DIM,
    HTML_FEATURE_DIM,
};
use crate::html::parse_document;
use crate::lang::{detect_language, LangInfo};
use crate::model::{
    CalibrationMethod, CalibratedRanker, GbdtConfig, GbdtFitSummary, GbdtModel, LogisticConfig,
    LogisticModel, RankerBackend, StratifiedCalibrator,
};
use crate::pos::{EnglishPosTagger, PosTagger};
use crate::tokenize::{extract_candidates, tokenize_document, CandidateStats};
use crate::types::{
    Config, DocQuality, DocumentInput, ExtractionResult, Keyphrase, SourceType, YakeNextError,
    ZoneKind,
};

/// Extracted candidate paired with its computed feature vector and embedding.
#[derive(Debug, Clone)]
pub struct FeaturizedCandidate {
    pub stats: CandidateStats,
    pub features: CandidateFeatures,
    pub embedding: Vec<f32>,
}

/// Complete featurized document output (used by both inference and supervised training).
#[derive(Debug, Clone)]
pub struct FeaturizedDocument {
    pub lang: LangInfo,
    pub quality: DocQuality,
    pub source_type: SourceType,
    pub candidates: Vec<FeaturizedCandidate>,
}

/// Main keyphrase extraction engine combining:
/// 1. Structured HTML boilerplate removal & section-tree extraction (with plain-text parity)
/// 2. Language & script detection (`whatlang`) + Unicode/entropy candidate boundaries
/// 3. Per-`(language, SourceType)` rolling corpus statistics (IDF, RIDF, PMI, stopword score)
/// 4. Pluggable multilingual embeddings + MDERank masked-doc shift + semantic variant pooling
/// 5. Two-stage residual scoring: universal `base_model` + optional additive `Δ_html` refiner
/// 6. Stratified post-hoc calibration producing cross-document `[0, 1]` probabilities
/// 7. MMR diversity selection preserving calibrated intrinsic relevance scores
pub struct Extractor {
    pub config: Config,
    pub corpus: CorpusStats,
    pub ranker: CalibratedRanker,
    pub embedder: Arc<dyn Embedder>,
    /// Pluggable UD POS tagger (defaults to pure-Rust [`EnglishPosTagger`]).
    pub pos_tagger: Option<Arc<dyn PosTagger>>,
    /// Toggle to evaluate the base text algorithm separately from HTML residual refinement.
    pub enable_html_refiner: bool,
    /// Toggle to run ablations with/without embeddings.
    pub enable_embeddings: bool,
}

impl Default for Extractor {
    fn default() -> Self {
        Self::new(Config::default())
    }
}

impl Extractor {
    pub fn new(config: Config) -> Self {
        let base_emb: Arc<dyn Embedder> = Arc::new(CharNgramEmbedder::default());
        let cached: Arc<dyn Embedder> = Arc::new(CachedEmbedder::new(base_emb, 16_384));
        Self {
            config,
            corpus: CorpusStats::new(),
            ranker: CalibratedRanker::zero_shot_default(),
            embedder: cached,
            pos_tagger: Some(Arc::new(EnglishPosTagger::default())),
            enable_html_refiner: true,
            enable_embeddings: true,
        }
    }

    /// Construct an `Extractor` preloaded with the shipped multi-domain English Histogram GBRT
    /// (`Inspec` + `KPTimes` + `OpenKP`) and real empirical background `CorpusStats`.
    ///
    /// For best accuracy (matching the benchmark's `Model2Vec` rows), pair with
    /// `.with_embedder(Arc::new(Model2VecEmbedder::from_pretrained("minishlab/potion-base-8M")?))`.
    pub fn pretrained_en(config: Config) -> Result<Self, YakeNextError> {
        let ranker = CalibratedRanker::pretrained_en()?;
        let corpus = CorpusStats::pretrained_en()?;
        Ok(Self::new(config).with_corpus(corpus).with_ranker(ranker))
    }

    pub fn with_pos_tagger(mut self, tagger: Option<Arc<dyn PosTagger>>) -> Self {
        self.pos_tagger = tagger;
        self
    }

    pub fn with_embedder(mut self, embedder: Arc<dyn Embedder>) -> Self {
        self.embedder = Arc::new(CachedEmbedder::new(embedder, 16_384));
        self
    }

    pub fn with_corpus(mut self, corpus: CorpusStats) -> Self {
        self.corpus = corpus;
        self
    }

    pub fn with_ranker(mut self, ranker: CalibratedRanker) -> Self {
        self.ranker = ranker;
        self
    }

    /// Ingest an unlabeled document into the `(language, SourceType)` rolling corpus
    /// statistics and semantic centroid.
    pub fn ingest_corpus_document(&mut self, input: &DocumentInput<'_>) {
        let parsed = parse_document(input.content, input.is_html, input.url);
        if parsed.body_text.chars().count() < self.config.min_doc_chars {
            return;
        }
        let doc_emb = if self.enable_embeddings {
            Some(self.embedder.embed_one(&parsed.body_text))
        } else {
            None
        };
        let tagger_ref = self.pos_tagger.as_deref();
        self.corpus
            .ingest_document(input, tagger_ref, doc_emb.as_deref());
    }

    /// Extract keyphrases with calibrated `[0, 1]` probabilities using the full pipeline.
    pub fn extract(&self, input: &DocumentInput<'_>) -> ExtractionResult {
        self.extract_with_mode(input, self.enable_html_refiner)
    }

    /// Extract keyphrases using ONLY the universal base text algorithm (disabling the
    /// additive HTML refiner) so structured vs unstructured behavior can be compared directly.
    pub fn extract_base_only(&self, input: &DocumentInput<'_>) -> ExtractionResult {
        self.extract_with_mode(input, false)
    }

    fn extract_with_mode(&self, input: &DocumentInput<'_>, use_html_refiner: bool) -> ExtractionResult {
        let feat_doc = self.featurize_document(input);

        // Early abstention on tiny or empty documents (e.g., 404 stubs, "Thanks!")
        if feat_doc.quality.main_char_len < self.config.min_doc_chars
            || feat_doc.candidates.is_empty()
        {
            return ExtractionResult {
                keyphrases: Vec::new(),
                language: feat_doc.lang.lang_code,
                language_confidence: feat_doc.lang.confidence,
                script: feat_doc.lang.script_name,
                quality: feat_doc.quality,
            };
        }

        let mut scored: Vec<MmrCandidate<Keyphrase>> = Vec::new();
        for fc in feat_doc.candidates {
            let (prob, raw_margin) = self.ranker.predict_score(
                &fc.features.base,
                &fc.features.html,
                fc.features.has_structure,
                feat_doc.source_type,
                use_html_refiner,
            );

            if prob < self.config.min_score {
                continue;
            }

            let kp = Keyphrase {
                text: fc.stats.display,
                canonical: fc.stats.canonical.clone(),
                score: prob,
                raw_margin,
                merged_variants: fc.stats.merged_variants,
                count: fc.stats.total_tf,
            };
            scored.push(MmrCandidate {
                item: kp,
                score: prob,
                embedding: fc.embedding,
                canonical: fc.stats.canonical,
                independent_tf: fc.stats.independent_tf,
                distinct_super_phrases: fc.stats.distinct_super_phrases,
                propn_ratio: fc.stats.propn_ratio,
                is_maximal_np: fc.stats.is_maximal_np,
                source_idf: fc.features.base[14],
            });
        }

        // Apply MMR diversity + nested-fragment suppression while preserving calibrated [0, 1] probabilities
        let selected = select_mmr(scored, self.config.top_k, self.config.mmr_lambda);
        let mut keyphrases: Vec<Keyphrase> = selected.into_iter().map(|(kp, _)| kp).collect();
        keyphrases.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.text.cmp(&b.text))
                .then_with(|| a.canonical.cmp(&b.canonical))
        });

        ExtractionResult {
            keyphrases,
            language: feat_doc.lang.lang_code,
            language_confidence: feat_doc.lang.confidence,
            script: feat_doc.lang.script_name,
            quality: feat_doc.quality,
        }
    }

    /// Run parsing, language detection, POS-guided NP chunking, corpus enrichment,
    /// semantic embedding + variant pooling, and feature extraction for a document.
    pub fn featurize_document(&self, input: &DocumentInput<'_>) -> FeaturizedDocument {
        let mut parsed = parse_document(input.content, input.is_html, input.url);
        let lang = detect_language(&parsed.body_text, input.language_hint);
        let tagger_ref = self.pos_tagger.as_deref();
        let (sentences, total_tokens, total_sentences) =
            tokenize_document(&parsed, &lang, tagger_ref);
        parsed.quality.token_count = total_tokens;

        if parsed.quality.main_char_len < self.config.min_doc_chars || total_tokens == 0 {
            return FeaturizedDocument {
                lang,
                quality: parsed.quality,
                source_type: input.source_type,
                candidates: Vec::new(),
            };
        }

        let raw_cands = extract_candidates(&parsed, &sentences, &lang);

        // Pre-prune candidates using cheap corpus/frequency/structure priority before embedding
        let mut cand_list: Vec<CandidateStats> = raw_cands.into_values().collect();
        cand_list.sort_by(|a, b| {
            let pa = prefilter_priority(a, &self.corpus, &lang.lang_code, input.source_type);
            let pb = prefilter_priority(b, &self.corpus, &lang.lang_code, input.source_type);
            pb.total_cmp(&pa)
                .then_with(|| a.display.cmp(&b.display))
                .then_with(|| a.canonical.cmp(&b.canonical))
        });
        cand_list.truncate(self.config.max_candidates);

        // Embed candidates + document + title/H1 + body section chunks
        let (pooled_cands, doc_emb, title_emb, section_embs) = if self.enable_embeddings
            && !cand_list.is_empty()
        {
            let cand_texts: Vec<&str> = cand_list.iter().map(|c| c.display.as_str()).collect();
            let cand_embs = self.embedder.embed_batch(&cand_texts);

            // Merge morphological/synonym variants before final scoring
            let paired: Vec<(CandidateStats, Vec<f32>)> =
                cand_list.into_iter().zip(cand_embs.into_iter()).collect();
            let pooled = pool_semantic_variants(paired, self.config.merge_similarity_threshold);

            let doc_emb = self.embedder.embed_one(&parsed.body_text);
            let title_combined = parsed
                .blocks
                .iter()
                .filter(|b| matches!(b.zone, ZoneKind::Title | ZoneKind::H1))
                .map(|b| b.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let title_emb = if !title_combined.is_empty() {
                Some(self.embedder.embed_one(&title_combined))
            } else {
                None
            };

            let section_texts: Vec<&str> = parsed
                .blocks
                .iter()
                .filter(|b| matches!(b.zone, ZoneKind::Body | ZoneKind::H2 | ZoneKind::H3))
                .map(|b| b.text.as_str())
                .filter(|t| t.chars().count() >= 15)
                .take(24)
                .collect();
            let section_embs = if section_texts.is_empty() {
                vec![doc_emb.clone()]
            } else {
                self.embedder.embed_batch(&section_texts)
            };

            (pooled, Some(doc_emb), title_emb, section_embs)
        } else {
            let dim = self.embedder.dim();
            let paired = cand_list
                .into_iter()
                .map(|c| (c, vec![0.0f32; dim]))
                .collect();
            (paired, None, None, Vec::new())
        };

        // Precompute semantic signals per candidate
        let mut sem_signals: Vec<SemanticSignals> = Vec::with_capacity(pooled_cands.len());
        let mut doc_sims: Vec<f64> = Vec::with_capacity(pooled_cands.len());

        for (cand, emb) in &pooled_cands {
            if let Some(ref d_emb) = doc_emb {
                let sim_doc = cosine_similarity(emb, d_emb).max(0.0);
                let sim_title_h1 = title_emb
                    .as_deref()
                    .map(|t| cosine_similarity(emb, t).max(0.0))
                    .unwrap_or(0.0);
                let mut max_sec = 0.0f64;
                let mut sum_sec = 0.0f64;
                for s_emb in &section_embs {
                    let s = cosine_similarity(emb, s_emb).max(0.0);
                    if s > max_sec {
                        max_sec = s;
                    }
                    sum_sec += s;
                }
                let mean_sec = if section_embs.is_empty() {
                    sim_doc
                } else {
                    sum_sec / section_embs.len() as f64
                };
                let mde_shift = masked_doc_shift(d_emb, emb, cand.total_tf, total_tokens);

                doc_sims.push(sim_doc);
                sem_signals.push(SemanticSignals {
                    sim_doc,
                    sim_title_h1,
                    max_section_sim: max_sec,
                    mean_section_sim: mean_sec,
                    mde_masked_shift: mde_shift,
                });
            } else {
                doc_sims.push(0.0);
                sem_signals.push(SemanticSignals::default());
            }
        }

        let cand_refs: Vec<&CandidateStats> = pooled_cands.iter().map(|(c, _)| c).collect();

        let dist = DocDistributionStats::from_candidates(
            &cand_refs,
            &doc_sims,
            total_sentences,
            total_tokens,
        );

        let mut featurized = Vec::with_capacity(pooled_cands.len());
        for ((cand, emb), sem) in pooled_cands.into_iter().zip(sem_signals.into_iter()) {
            let corpus_sig = self.corpus.query_candidate(
                &cand.canonical,
                &cand.tokens,
                &lang.lang_code,
                input.source_type,
                if self.enable_embeddings {
                    Some(emb.as_slice())
                } else {
                    None
                },
            );
            let features = build_features(
                &cand,
                &corpus_sig,
                &sem,
                &dist,
                &parsed.quality,
                &lang,
                input.source_type,
            );
            featurized.push(FeaturizedCandidate {
                stats: cand,
                features,
                embedding: emb,
            });
        }

        FeaturizedDocument {
            lang,
            quality: parsed.quality,
            source_type: input.source_type,
            candidates: featurized,
        }
    }
}

fn prefilter_priority(
    cand: &CandidateStats,
    corpus: &CorpusStats,
    lang_code: &str,
    source_type: SourceType,
) -> f64 {
    let cs = corpus.query_candidate(&cand.canonical, &cand.tokens, lang_code, source_type, None);
    let stop_factor = (1.0 - 0.85 * cs.corpus_stopword_score).max(0.05);
    let heading_bonus = if cand.in_any_heading() { 1.6 } else { 0.0 };
    let em_bonus = if cand.in_emphasis || cand.in_anchor {
        0.7
    } else {
        0.0
    };
    let score = (cand.total_tf as f64).ln_1p() * (1.0 + 0.4 * cs.source_idf + 0.5 * cs.ridf.max(0.0))
        + 0.7 * (cand.blocks.len() as f64).ln_1p()
        + 0.5 * cand.c_value
        + 0.4 * cand.cooccurrence_pagerank
        + heading_bonus
        + em_bonus;
    score * stop_factor
}

// ============================================================================
// Supervised / Silver-Label Trainer (Two-Stage Residual GBDT + Calibration)
// ============================================================================

/// A labeled training or calibration document (compatible with OpenKP, Inspec,
/// KPTimes, or LLM silver-labeled HTML/plain-text datasets).
#[derive(Debug, Clone)]
pub struct LabeledDocument {
    pub content: String,
    pub is_html: bool,
    pub source_type: SourceType,
    pub language_hint: Option<String>,
    /// Ground-truth relevant keyphrases (empty vector for junk/abstention docs!).
    pub gold_keyphrases: Vec<String>,
}

impl LabeledDocument {
    pub fn as_input(&self) -> DocumentInput<'_> {
        DocumentInput {
            content: &self.content,
            is_html: self.is_html,
            source_type: self.source_type,
            language_hint: self.language_hint.as_deref(),
            url: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// Standardized L2-regularized pointwise logistic regression (`base + Δ_html`).
    /// Recommended for small/medium datasets (10–500 docs) and zero-shot cross-lingual transfer.
    Logistic,
    /// Second-order Newton-step GBDT (`base + Δ_html`).
    /// Recommended for large labeled corpora (500+ docs, e.g., OpenKP / KPTimes).
    Gbdt,
}

#[derive(Debug, Clone)]
pub struct TrainingConfig {
    pub model_kind: ModelKind,
    pub base_logistic: LogisticConfig,
    pub html_logistic: LogisticConfig,
    pub base_gbdt: GbdtConfig,
    pub html_gbdt: GbdtConfig,
    pub calibration_method: CalibrationMethod,
    pub min_calibration_slice_samples: usize,
    /// Optional cap on negative candidates per training document (`0` = keep all negatives).
    /// When set, `StratifiedCalibrator` is fitted on the unsampled calibration split (or applies
    /// exact prior-odds correction) so predicted `[0, 1]` probabilities remain unbiased.
    pub max_negatives_per_doc: usize,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            model_kind: ModelKind::Logistic,
            base_logistic: LogisticConfig {
                l2_reg: 10.0,
                max_iters: 250,
                learning_rate: 0.12,
                scale_pos_weight: 5.0,
            },
            html_logistic: LogisticConfig {
                l2_reg: 14.0,
                max_iters: 180,
                learning_rate: 0.10,
                scale_pos_weight: 5.0,
            },
            base_gbdt: GbdtConfig {
                n_estimators: 120,
                learning_rate: 0.08,
                max_depth: 4,
                l2_reg: 4.0,
                l1_reg: 0.1,
                min_child_hessian: 1.0,
                min_split_gain: 0.05,
                max_bins: 32,
                scale_pos_weight: 4.0,
                subsample: 0.8,
                colsample_bytree: 0.8,
                early_stopping_rounds: 15,
                seed: 42,
            },
            html_gbdt: GbdtConfig {
                n_estimators: 60,
                learning_rate: 0.07,
                max_depth: 3,
                l2_reg: 5.0,
                l1_reg: 0.1,
                min_child_hessian: 1.0,
                min_split_gain: 0.05,
                max_bins: 24,
                scale_pos_weight: 4.0,
                subsample: 0.8,
                colsample_bytree: 0.8,
                early_stopping_rounds: 12,
                seed: 101,
            },
            calibration_method: CalibrationMethod::Platt,
            min_calibration_slice_samples: 40,
            max_negatives_per_doc: 0,
        }
    }
}

/// Diagnostic report returned by [`Trainer::fit_with_report`].
#[derive(Debug, Clone, Default)]
pub struct TrainingReport {
    pub train_rows: usize,
    pub train_positives: usize,
    pub cal_rows: usize,
    pub cal_positives: usize,
    pub base_gbdt_summary: Option<GbdtFitSummary>,
    pub html_gbdt_summary: Option<GbdtFitSummary>,
}

/// Trains a non-heuristic two-stage residual model (`base + Δ_html`) and fits
/// stratified cross-document `[0, 1]` probability calibration on held-out calibration docs.
pub struct Trainer;

impl Trainer {
    pub fn fit(
        extractor: &Extractor,
        train_docs: &[LabeledDocument],
        cal_docs: &[LabeledDocument],
        cfg: &TrainingConfig,
    ) -> Result<CalibratedRanker, YakeNextError> {
        let (ranker, _) = Self::fit_with_report(extractor, train_docs, cal_docs, cfg)?;
        Ok(ranker)
    }

    /// Train `base + Δ_html` with validation early stopping (when `cal_docs` is non-empty),
    /// fit stratified probability calibration on held-out `cal_docs`, and return fit diagnostics
    /// including normalized feature gain importances.
    pub fn fit_with_report(
        extractor: &Extractor,
        train_docs: &[LabeledDocument],
        cal_docs: &[LabeledDocument],
        cfg: &TrainingConfig,
    ) -> Result<(CalibratedRanker, TrainingReport), YakeNextError> {
        let mut base_x: Vec<Vec<f64>> = Vec::new();
        let mut base_y: Vec<f64> = Vec::new();
        let mut html_rows: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::new();

        for doc in train_docs {
            let gold_set = normalize_gold_set(&doc.gold_keyphrases);
            let fdoc = extractor.featurize_document(&doc.as_input());
            let mut neg_kept = 0usize;
            for fc in fdoc.candidates {
                let y = if candidate_matches_gold(&fc.stats, &gold_set) {
                    1.0
                } else {
                    0.0
                };
                if y < 0.5 && cfg.max_negatives_per_doc > 0 {
                    if neg_kept >= cfg.max_negatives_per_doc {
                        continue;
                    }
                    neg_kept += 1;
                }
                let b_vec = fc.features.base.to_vec();
                if fc.features.has_structure {
                    html_rows.push((b_vec.clone(), fc.features.html.to_vec(), y));
                }
                base_x.push(b_vec);
                base_y.push(y);
            }
        }

        if base_x.is_empty() {
            return Err(YakeNextError::Training(
                "no candidates extracted from training docs".into(),
            ));
        }

        // Pre-featurize calibration/validation docs once (used for GBDT early stopping + Platt/Isotonic calibration)
        let cal_source = if cal_docs.is_empty() {
            train_docs
        } else {
            cal_docs
        };
        let has_distinct_val = !cal_docs.is_empty();

        let mut cal_featurized: Vec<(SourceType, FeaturizedCandidate, f64)> = Vec::new();
        let mut val_base_x: Vec<Vec<f64>> = Vec::new();
        let mut val_base_y: Vec<f64> = Vec::new();
        let mut val_html_rows: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::new();

        for doc in cal_source {
            let gold_set = normalize_gold_set(&doc.gold_keyphrases);
            let fdoc = extractor.featurize_document(&doc.as_input());
            for fc in fdoc.candidates {
                let y = if candidate_matches_gold(&fc.stats, &gold_set) {
                    1.0
                } else {
                    0.0
                };
                if has_distinct_val {
                    let b_vec = fc.features.base.to_vec();
                    if fc.features.has_structure {
                        val_html_rows.push((b_vec.clone(), fc.features.html.to_vec(), y));
                    }
                    val_base_x.push(b_vec);
                    val_base_y.push(y);
                }
                cal_featurized.push((doc.source_type, fc, y));
            }
        }

        let mut base_gbdt_summary = None;
        let mut html_gbdt_summary = None;

        let backend = match cfg.model_kind {
            ModelKind::Logistic => {
                let base_lr = LogisticModel::fit(&base_x, &base_y, None, &cfg.base_logistic)?;
                let html_refiner = if html_rows.len() >= 30 {
                    let mut hx = Vec::with_capacity(html_rows.len());
                    let mut hy = Vec::with_capacity(html_rows.len());
                    let mut init_m = Vec::with_capacity(html_rows.len());
                    for (bf, mut hf, y) in html_rows {
                        let bm = base_lr.predict_margin(&bf);
                        hf[0] = bm;
                        hx.push(hf);
                        hy.push(y);
                        init_m.push(bm);
                    }
                    Some(LogisticModel::fit(&hx, &hy, Some(&init_m), &cfg.html_logistic)?)
                } else {
                    None
                };
                RankerBackend::TrainedResidualLogistic {
                    base_lr,
                    html_refiner,
                }
            }
            ModelKind::Gbdt => {
                let val_opt = if has_distinct_val && val_base_x.len() >= 30 {
                    Some((val_base_x.as_slice(), val_base_y.as_slice(), None))
                } else {
                    None
                };
                let (base_gbdt, b_sum) =
                    GbdtModel::fit_with_validation(&base_x, &base_y, None, val_opt, &cfg.base_gbdt)?;
                base_gbdt_summary = Some(b_sum);

                let html_refiner = if html_rows.len() >= 30 {
                    let mut hx = Vec::with_capacity(html_rows.len());
                    let mut hy = Vec::with_capacity(html_rows.len());
                    let mut init_m = Vec::with_capacity(html_rows.len());
                    for (bf, mut hf, y) in html_rows {
                        let bm = base_gbdt.predict_margin(&bf);
                        hf[0] = bm;
                        hx.push(hf);
                        hy.push(y);
                        init_m.push(bm);
                    }

                    let mut vhx = Vec::new();
                    let mut vhy = Vec::new();
                    let mut v_init = Vec::new();
                    if has_distinct_val && val_html_rows.len() >= 20 {
                        for (bf, mut hf, y) in val_html_rows {
                            let bm = base_gbdt.predict_margin(&bf);
                            hf[0] = bm;
                            vhx.push(hf);
                            vhy.push(y);
                            v_init.push(bm);
                        }
                    }
                    let h_val_opt = if !vhx.is_empty() {
                        Some((vhx.as_slice(), vhy.as_slice(), Some(v_init.as_slice())))
                    } else {
                        None
                    };
                    let (hm, h_sum) = GbdtModel::fit_with_validation(
                        &hx,
                        &hy,
                        Some(&init_m),
                        h_val_opt,
                        &cfg.html_gbdt,
                    )?;
                    html_gbdt_summary = Some(h_sum);
                    Some(hm)
                } else {
                    None
                };
                RankerBackend::TrainedResidualGbdt {
                    base_gbdt,
                    html_refiner,
                }
            }
        };

        let uncalibrated = CalibratedRanker {
            backend,
            calibrator: StratifiedCalibrator::default(),
        };

        // Stage 3: Fit stratified post-hoc probability calibration on held-out calibration docs
        let mut cal_margins = Vec::with_capacity(cal_featurized.len() * 2);
        let mut cal_labels = Vec::with_capacity(cal_featurized.len() * 2);
        let mut cal_sources = Vec::with_capacity(cal_featurized.len() * 2);
        let mut cal_has_html = Vec::with_capacity(cal_featurized.len() * 2);

        for (source_type, fc, y) in &cal_featurized {
            let (_, full_margin) = uncalibrated.predict_score(
                &fc.features.base,
                &fc.features.html,
                fc.features.has_structure,
                *source_type,
                true,
            );
            cal_margins.push(full_margin);
            cal_labels.push(*y);
            cal_sources.push(*source_type);
            cal_has_html.push(fc.features.has_structure);

            if fc.features.has_structure {
                let (_, base_margin) = uncalibrated.predict_score(
                    &fc.features.base,
                    &fc.features.html,
                    false,
                    *source_type,
                    false,
                );
                cal_margins.push(base_margin);
                cal_labels.push(*y);
                cal_sources.push(*source_type);
                cal_has_html.push(false);
            }
        }

        let calibrator = StratifiedCalibrator::fit(
            &cal_margins,
            &cal_labels,
            &cal_sources,
            &cal_has_html,
            cfg.calibration_method,
            cfg.min_calibration_slice_samples,
        );

        let report = TrainingReport {
            train_rows: base_x.len(),
            train_positives: base_y.iter().filter(|&&y| y > 0.5).count(),
            cal_rows: cal_featurized.len(),
            cal_positives: cal_featurized.iter().filter(|(_, _, y)| *y > 0.5).count(),
            base_gbdt_summary,
            html_gbdt_summary,
        };

        Ok((
            CalibratedRanker {
                backend: uncalibrated.backend,
                calibrator,
            },
            report,
        ))
    }
}

pub fn normalize_gold_set(gold: &[String]) -> HashSet<String> {
    gold.iter()
        .map(|g| normalize_match_key(g))
        .filter(|s| !s.is_empty())
        .collect()
}

pub fn normalize_match_key(s: &str) -> String {
    s.trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Checks whether a candidate (or any of its merged variants/acronyms) matches a gold keyphrase.
pub fn candidate_matches_gold(cand: &CandidateStats, gold_set: &HashSet<String>) -> bool {
    if gold_set.contains(&normalize_match_key(&cand.canonical))
        || gold_set.contains(&normalize_match_key(&cand.display))
    {
        return true;
    }
    for v in &cand.merged_variants {
        if gold_set.contains(&normalize_match_key(v)) {
            return true;
        }
    }
    false
}

/// Helper verifying compile-time feature dimension alignment.
#[allow(dead_code)]
const _ASSERT_DIMS: (usize, usize) = (BASE_FEATURE_DIM, HTML_FEATURE_DIM);
