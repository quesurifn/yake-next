use std::collections::{HashMap, HashSet};

use unicode_segmentation::UnicodeSegmentation;

use crate::lang::{is_unsegmented_char, LangInfo};
use crate::pos::{PosTag, PosTagger, TaggedToken};
use crate::types::{ParsedDocument, ZoneKind};

/// Internal safety ceiling for syntactic noun phrases (never exposed to users).
/// Phrase length is determined naturally by POS NP chunking + head-noun decomposition.
pub const INTERNAL_MAX_NP_LEN: usize = 4;

/// A single tokenized sentence belonging to one structural block.
#[derive(Debug, Clone)]
pub struct SentenceTokens {
    pub zone: ZoneKind,
    pub block_index: usize,
    pub section_id: usize,
    pub sentence_index: usize,
    /// Present when a `PosTagger` handled this language (e.g., English).
    pub tagged: Option<Vec<TaggedToken>>,
    /// Fallback raw/normalized tokens when no `PosTagger` is active.
    pub raw_tokens: Vec<String>,
    pub norm_tokens: Vec<String>,
    pub is_boundary: Vec<bool>,
}

/// All in-document observations for a single candidate keyphrase before corpus/embedding enrichment.
#[derive(Debug, Clone)]
pub struct CandidateStats {
    pub canonical: String,
    pub display: String,
    pub ngram_len: usize,
    pub tokens: Vec<String>,
    /// Total occurrences across body + heading sentences (including as sub-NP).
    pub total_tf: usize,
    /// Occurrences as a standalone maximal NP (NOT strictly nested inside a longer NP).
    pub independent_tf: usize,
    /// Occurrences strictly in `Body` blocks (used for Heading <-> Body corroboration).
    pub body_tf: usize,
    /// Structural zone flags.
    pub in_title: bool,
    pub in_meta_desc: bool,
    pub in_h1: bool,
    pub in_h2: bool,
    pub in_h3: bool,
    pub in_emphasis: bool,
    pub in_anchor: bool,
    /// Distinct block indices where this candidate appears.
    pub blocks: HashSet<usize>,
    /// Distinct sentence indices where this candidate appears (crucial for 1-paragraph docs!).
    pub sentences: HashSet<usize>,
    /// Distinct section IDs where this candidate appears in headings vs body.
    pub heading_sections: HashSet<usize>,
    pub body_sections: HashSet<usize>,
    /// Earliest block & sentence indices.
    pub first_block_index: usize,
    pub first_sentence_index: usize,
    /// Unstructured lead <-> body corroboration (appears in opening sentence/block AND recurs later).
    pub lead_body_corroborated: bool,
    /// Left/right adjacent token frequencies for local branching entropy & accessor variety.
    pub left_neighbors: HashMap<String, usize>,
    pub right_neighbors: HashMap<String, usize>,
    /// Syntactic / POS signals (populated accurately when `PosTagger` is active).
    pub propn_ratio: f64,
    pub is_maximal_np: bool,
    pub distinct_super_phrases: usize,
    /// Script-gated casing & acronym signals.
    pub mid_sentence_cap_count: usize,
    /// Number of times this candidate's surface form started with a lowercase letter
    /// (distinguishes true 100%-capitalized proper surnames like `Lehman` from common nouns
    /// like `platform`, `court`, `bank` without any blacklist!).
    pub lowercase_surface_count: usize,
    pub acronym_count: usize,
    pub is_technical: bool,
    /// Frantzi C-value (nested termhood) computed after all candidates are collected.
    pub c_value: f64,
    /// Frequency-discounted in-document PMI (0.0 for hapax `tf <= 1` to kill 3-gram bloat!).
    pub in_doc_pmi: f64,
    /// PageRank centrality on the in-document sentence co-occurrence graph.
    pub cooccurrence_pagerank: f64,
    /// Local single-doc stopword likelihood (fallback guard when no POS tagger & cold corpus).
    pub local_stopword_likelihood: f64,
    /// Merged variants (e.g., inline acronyms like `RAG` or morphological surface forms).
    pub merged_variants: Vec<String>,
    /// Surface form counts to select the cleanest display casing/pluralization.
    pub surface_counts: HashMap<String, usize>,
}

impl CandidateStats {
    pub fn in_any_heading(&self) -> bool {
        self.in_title || self.in_h1 || self.in_h2 || self.in_h3
    }

    pub fn heading_body_corroborated(&self) -> bool {
        self.in_any_heading() && self.body_tf > 0
    }

    pub fn section_heading_aligned(&self) -> bool {
        if (self.in_title || self.in_h1) && self.body_tf > 0 {
            return true;
        }
        self.heading_sections
            .iter()
            .any(|sec| self.body_sections.contains(sec))
    }

    pub fn left_branching_entropy(&self) -> f64 {
        shannon_entropy(&self.left_neighbors)
    }

    pub fn right_branching_entropy(&self) -> f64 {
        shannon_entropy(&self.right_neighbors)
    }

    pub fn left_accessor_variety(&self) -> usize {
        self.left_neighbors.len()
    }

    pub fn right_accessor_variety(&self) -> usize {
        self.right_neighbors.len()
    }

    /// YAKE's context relatedness concept (`T_Rel` analog): lower when surrounded by
    /// many distinct neighbors relative to frequency (stopword-like), higher when focused.
    pub fn local_context_focus(&self) -> f64 {
        let tf = self.total_tf.max(1) as f64;
        let dl = self.left_neighbors.len() as f64;
        let dr = self.right_neighbors.len() as f64;
        1.0 / (1.0 + 0.5 * (dl + dr) / tf)
    }

    /// Fraction of occurrences where this phrase stood independently as a full NP
    /// (1.0 for standalone terms; 0.0 for clipped fragments that only live inside one super-phrase).
    pub fn independent_tf_ratio(&self) -> f64 {
        (self.independent_tf as f64 / self.total_tf.max(1) as f64).clamp(0.0, 1.0)
    }
}

/// Split document blocks into sentences and tokenize/POS-tag each sentence.
/// Returns `(sentences, total_word_tokens, total_body_sentences)`.
pub fn tokenize_document(
    doc: &ParsedDocument,
    lang: &LangInfo,
    pos_tagger: Option<&dyn PosTagger>,
) -> (Vec<SentenceTokens>, usize, usize) {
    let use_pos = pos_tagger
        .map(|t| t.supports_language(&lang.lang_code))
        .unwrap_or(false);

    let mut all_sentences = Vec::new();
    let mut total_word_tokens = 0usize;
    let mut next_sent_idx = 0usize;

    for block in &doc.blocks {
        let is_inline_zone = matches!(block.zone, ZoneKind::Emphasis | ZoneKind::Anchor);
        let raw_sents: Vec<&str> = if is_inline_zone {
            vec![block.text.as_str()]
        } else {
            let s: Vec<&str> = block
                .text
                .unicode_sentences()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if s.is_empty() {
                vec![block.text.as_str()]
            } else {
                s
            }
        };

        for sent_text in raw_sents {
            let sent_idx = if is_inline_zone {
                // Attach inline emphasis/anchor to its owning block's first sentence index
                next_sent_idx.saturating_sub(1)
            } else {
                let idx = next_sent_idx;
                next_sent_idx += 1;
                idx
            };

            if use_pos {
                let tagged = pos_tagger.unwrap().tag_sentence(sent_text);
                let word_count = tagged
                    .iter()
                    .filter(|t| t.pos != PosTag::Punct && !t.lemma.is_empty())
                    .count();
                if !is_inline_zone {
                    total_word_tokens += word_count;
                }
                all_sentences.push(SentenceTokens {
                    zone: block.zone,
                    block_index: block.block_index,
                    section_id: block.section_id,
                    sentence_index: sent_idx,
                    tagged: Some(tagged),
                    raw_tokens: Vec::new(),
                    norm_tokens: Vec::new(),
                    is_boundary: Vec::new(),
                });
            } else {
                let (raw_tokens, norm_tokens, is_boundary) = if lang.is_whitespace_delimited {
                    tokenize_spaced_text(sent_text)
                } else {
                    tokenize_unsegmented_text(sent_text)
                };
                let word_count = is_boundary.iter().filter(|&&b| !b).count();
                if !is_inline_zone {
                    total_word_tokens += word_count;
                }
                all_sentences.push(SentenceTokens {
                    zone: block.zone,
                    block_index: block.block_index,
                    section_id: block.section_id,
                    sentence_index: sent_idx,
                    tagged: None,
                    raw_tokens,
                    norm_tokens,
                    is_boundary,
                });
            }
        }
    }

    (all_sentences, total_word_tokens, next_sent_idx.max(1))
}

/// Extract keyphrase candidates using:
/// - **POS Noun-Phrase Chunking + Head-Noun Decomposition** when a `PosTagger` is active
///   (zero stopword lists, zero verb/clause leakage, natural varying n-gram lengths!)
/// - **Unicode/CJK fallback + single-doc context-diversity guard** when no `PosTagger` is active.
pub fn extract_candidates(
    doc: &ParsedDocument,
    sentences: &[SentenceTokens],
    lang: &LangInfo,
) -> HashMap<String, CandidateStats> {
    let mut candidates: HashMap<String, CandidateStats> = HashMap::new();
    let mut unigram_counts: HashMap<String, usize> = HashMap::new();
    let mut total_unigrams = 0usize;

    let body_sent_indices: Vec<usize> = sentences
        .iter()
        .filter(|s| s.zone == ZoneKind::Body)
        .map(|s| s.sentence_index)
        .collect();
    let first_body_sent = body_sent_indices.first().copied().unwrap_or(0);
    let last_body_sent = body_sent_indices.last().copied().unwrap_or(0);
    let has_multiple_body_sents = last_body_sent > first_body_sent;

    for sent in sentences {
        let is_body_or_heading = !matches!(sent.zone, ZoneKind::Emphasis | ZoneKind::Anchor);

        if let Some(ref tagged) = sent.tagged {
            // Count lemmatized content/all unigrams for discounted PMI
            if is_body_or_heading {
                for tok in tagged {
                    if tok.pos != PosTag::Punct && !tok.lemma.is_empty() {
                        *unigram_counts.entry(tok.lemma.clone()).or_insert(0) += 1;
                        total_unigrams += 1;
                    }
                }
            }
            extract_pos_np_candidates(sent, tagged, &mut candidates);
        } else {
            if is_body_or_heading {
                for (i, tok) in sent.norm_tokens.iter().enumerate() {
                    if !sent.is_boundary[i] {
                        *unigram_counts.entry(tok.clone()).or_insert(0) += 1;
                        total_unigrams += 1;
                    }
                }
            }
            extract_fallback_candidates(sent, lang, &mut candidates);
        }
    }

    // Choose cleanest display form & compute lead-body corroboration
    for cand in candidates.values_mut() {
        if let Some((best_surface, _)) = cand.surface_counts.iter().max_by(|(sa, ca), (sb, cb)| {
            ca.cmp(cb)
                .then_with(|| {
                    let ua = sa.chars().filter(|c| c.is_uppercase()).count();
                    let ub = sb.chars().filter(|c| c.is_uppercase()).count();
                    ua.cmp(&ub)
                })
                .then_with(|| sb.cmp(sa))
        }) {
            cand.display = best_surface.clone();
        }

        if has_multiple_body_sents {
            // Lead window: first 2 body sentences vs later sentences
            let lead_cutoff = first_body_sent + 1;
            let in_lead = cand.sentences.iter().any(|&s| s <= lead_cutoff);
            let in_later = cand.sentences.iter().any(|&s| s > lead_cutoff);
            cand.lead_body_corroborated = in_lead && in_later;
        }
    }

    // Inline acronym resolution: `Retrieval-Augmented Generation (RAG)`, `command-line interface (CLI)`
    merge_inline_acronyms(doc, &mut candidates);

    // Unambiguous proper-noun surname coreference: `Tom Lehman` <- `Lehman`,
    // `Anthony Goldbloom` <- `Goldbloom`, `Sid Sijbrandij` <- `Sijbrandij`.
    merge_proper_noun_coreferences(&mut candidates);

    // Frantzi C-value + distinct super-phrase tracking (resolves 1-gram vs 2-gram vs 3-gram!)
    compute_c_values_and_nesting(&mut candidates);

    // Frequency-discounted in-doc PMI (0.0 for hapax tf==1 -> kills 3-gram inflation!)
    compute_discounted_in_doc_pmi(&mut candidates, &unigram_counts, total_unigrams.max(1));

    // Sentence-level co-occurrence PageRank (works on 1-paragraph news AND multi-block HTML!)
    compute_cooccurrence_pagerank(&mut candidates);

    candidates
}

/// Extract syntactic Noun Phrases using the PatternRank / `pke` UD grammar:
/// - Core NP: `<ADJ>* <NOUN | PROPN>+` (up to `INTERNAL_MAX_NP_LEN = 4` tokens)
/// - Prepositional NP: `<NOUN|PROPN> "of" <NOUN|PROPN>` (e.g., `repositories of code`)
///
/// Plus Head-Noun & Compound Sub-NP decomposition so standalone single words
/// (`competition`, `science`, `Kaggle`, `Google`) and multi-word compounds
/// (`data science`, `machine learning competitions`, `Google Cloud Platform`)
/// compete fairly without any user-facing `max_ngram` parameter!
fn extract_pos_np_candidates(
    sent: &SentenceTokens,
    tagged: &[TaggedToken],
    candidates: &mut HashMap<String, CandidateStats>,
) {
    let n = tagged.len();
    let mut i = 0;

    while i < n {
        // An NP chunk may start with zero or more ADJ followed by one or more NOUN/PROPN
        if !tagged[i].pos.is_np_modifier() {
            i += 1;
            continue;
        }

        let start = i;
        while i < n && tagged[i].pos == PosTag::Adj {
            i += 1;
        }
        let noun_start = i;
        while i < n && tagged[i].pos.is_nominal() {
            i += 1;
        }

        // Must end on at least one NOUN or PROPN (pure adjective spans are rejected!)
        if i == noun_start {
            // Reached end of adjectives without a following noun
            continue;
        }

        // Allow `ADJ+ NOUN+` or `NOUN+ ADJ NOUN+`? Core grammar already captured `[start..i]`.
        let chunk_end = i;
        let chunk_len = chunk_end - start;

        // Clean grammatical boundary: if a chunk starts with lowercase common-noun role/title
        // words followed by a multi-word proper-noun entity (`co-founder CEO Anthony Goldbloom`,
        // `chief economist Hal Varian`, `cofounders Mike Bartlett`), split off the pure proper-noun
        // entity (`Anthony Goldbloom`, `Hal Varian`, `Mike Bartlett`) as its own maximal NP
        // instead of gluing the job title onto the person's name!
        if chunk_len >= 3 {
            let first_propn_run = (start..chunk_end).find(|&k| {
                tagged[k].pos == PosTag::Propn
                    && !tagged[k].is_acronym
                    && k + 1 < chunk_end
                    && tagged[k + 1].pos == PosTag::Propn
                    && !tagged[k + 1].is_acronym
            });
            if let Some(p_start) = first_propn_run {
                let prefix_has_role_noun = (start..p_start).any(|k| {
                    tagged[k].pos == PosTag::Noun
                        || tagged[k].is_acronym
                        || is_role_title_noun(&tagged[k].lemma)
                });
                if p_start > start && prefix_has_role_noun {
                    // Record the clean proper-noun entity as a maximal NP
                    record_pos_span(sent, tagged, p_start, chunk_end, true, candidates);
                    // Also record any constituent proper nouns inside it as sub-NPs
                    for k in p_start..chunk_end {
                        record_pos_span(sent, tagged, k, k + 1, false, candidates);
                    }
                    continue;
                }
            }
        }

        // Emit maximal NP (if within internal ceiling <= 4; if longer, take cohesive 2..=4 spans)
        if chunk_len <= INTERNAL_MAX_NP_LEN {
            record_pos_span(sent, tagged, start, chunk_end, true, candidates);

            // Decompose multi-word NPs into cohesive nominal sub-spans (sub-NPs & head/modifier nouns)
            // WITHOUT marking them as independent occurrences (`is_maximal = false`) so pure nested
            // fragments are distinguishable from terms that also appear standalone!
            if chunk_len >= 2 {
                // 1. Sub-phrases of length 2..(chunk_len) that are themselves valid `<ADJ>* <NOUN|PROPN>+`
                for sub_start in start..chunk_end {
                    for sub_end in (sub_start + 1)..=chunk_end {
                        let sub_len = sub_end - sub_start;
                        if sub_len == chunk_len || sub_len > INTERNAL_MAX_NP_LEN {
                            continue;
                        }
                        let sub = &tagged[sub_start..sub_end];
                        // Must end on a NOUN or PROPN and contain only valid NP modifiers
                        if !sub.last().unwrap().pos.is_nominal() {
                            continue;
                        }
                        // For single-word decomposition, only emit NOUN/PROPN (never bare ADJ)
                        if sub_len == 1 && !sub[0].pos.is_nominal() {
                            continue;
                        }
                        // Don't emit leading-adjective sub-fragments that split a proper noun person/org
                        // unless it's the trailing proper noun or full noun compound
                        record_pos_span(sent, tagged, sub_start, sub_end, false, candidates);
                    }
                }
            }
        } else {
            // Long noun chain (> 4 words): emit trailing 2..=4 word noun compounds + constituent nouns
            let tail_start = chunk_end - INTERNAL_MAX_NP_LEN;
            record_pos_span(sent, tagged, tail_start, chunk_end, true, candidates);
            for sub_start in start..chunk_end {
                let max_end = (sub_start + 3).min(chunk_end);
                for sub_end in (sub_start + 1)..=max_end {
                    let sub = &tagged[sub_start..sub_end];
                    if sub.last().unwrap().pos.is_nominal() {
                        let is_max = sub_end == chunk_end && (sub_end - sub_start) >= 2;
                        record_pos_span(sent, tagged, sub_start, sub_end, is_max, candidates);
                    }
                }
            }
        }

        // Also check optional `<NOUN|PROPN> of <NOUN|PROPN>` pattern right after this NP
        if chunk_end + 1 < n
            && tagged[chunk_end].lemma == "of"
            && tagged[chunk_end + 1].pos.is_nominal()
        {
            let prep_start = chunk_end - 1; // head noun before "of"
            let mut prep_end = chunk_end + 2;
            if prep_end < n && tagged[prep_end].pos.is_nominal() && (prep_end - prep_start) < 4 {
                prep_end += 1;
            }
            if prep_end - prep_start <= INTERNAL_MAX_NP_LEN {
                record_pos_span(sent, tagged, prep_start, prep_end, true, candidates);
            }
        }
    }
}

fn record_pos_span(
    sent: &SentenceTokens,
    tagged: &[TaggedToken],
    start: usize,
    end: usize,
    is_maximal: bool,
    candidates: &mut HashMap<String, CandidateStats>,
) {
    let slice = &tagged[start..end];
    if slice.is_empty() {
        return;
    }

    // Reject single-character non-technical tokens or pure numeric tokens
    if slice
        .iter()
        .all(|t| t.lemma.chars().all(|c| c.is_numeric() || !c.is_alphanumeric()))
    {
        return;
    }
    if slice.len() == 1 && slice[0].lemma.chars().count() < 2 && !slice[0].is_technical {
        return;
    }
    if slice.iter().any(|t| t.lemma.is_empty()) {
        return;
    }

    // Reject generic grammatical determiner-quantifiers (`many`, `several`, `other`, `such`, `same`)
    // that Penn Treebank tags `JJ` as the opening token of a multi-word NP.
    if slice.len() > 1 && is_generic_determiner_adj(&slice[0].lemma) {
        return;
    }

    let tokens: Vec<String> = slice.iter().map(|t| t.lemma.clone()).collect();
    let canonical = tokens.join(" ");
    let display = slice
        .iter()
        .map(|t| t.surface.as_str())
        .collect::<Vec<_>>()
        .join(" ");

    let propn_cnt = slice.iter().filter(|t| t.pos == PosTag::Propn).count();
    let propn_ratio = propn_cnt as f64 / slice.len() as f64;
    let is_tech = slice.iter().any(|t| t.is_technical);
    let has_acro = slice.iter().any(|t| t.is_acronym);
    let has_mid_cap = slice.iter().any(|t| t.is_mid_sentence_cap);

    let is_body_or_heading = !matches!(sent.zone, ZoneKind::Emphasis | ZoneKind::Anchor);

    let entry = candidates.entry(canonical.clone()).or_insert_with(|| CandidateStats {
        canonical,
        display: display.clone(),
        ngram_len: slice.len(),
        tokens,
        total_tf: 0,
        independent_tf: 0,
        body_tf: 0,
        in_title: false,
        in_meta_desc: false,
        in_h1: false,
        in_h2: false,
        in_h3: false,
        in_emphasis: false,
        in_anchor: false,
        blocks: HashSet::new(),
        sentences: HashSet::new(),
        heading_sections: HashSet::new(),
        body_sections: HashSet::new(),
        first_block_index: sent.block_index,
        first_sentence_index: sent.sentence_index,
        lead_body_corroborated: false,
        left_neighbors: HashMap::new(),
        right_neighbors: HashMap::new(),
        propn_ratio,
        is_maximal_np: is_maximal,
        distinct_super_phrases: 0,
        mid_sentence_cap_count: 0,
        lowercase_surface_count: 0,
        acronym_count: 0,
        is_technical: is_tech,
        c_value: 0.0,
        in_doc_pmi: 0.0,
        cooccurrence_pagerank: 0.0,
        local_stopword_likelihood: 0.0,
        merged_variants: Vec::new(),
        surface_counts: HashMap::new(),
    });

    entry.propn_ratio = entry.propn_ratio.max(propn_ratio);
    entry.is_maximal_np |= is_maximal;
    entry.is_technical |= is_tech;

    match sent.zone {
        ZoneKind::Title => {
            entry.in_title = true;
            entry.total_tf += 1;
            if is_maximal {
                entry.independent_tf += 1;
            }
            entry.heading_sections.insert(sent.section_id);
        }
        ZoneKind::MetaDescription => {
            entry.in_meta_desc = true;
            entry.total_tf += 1;
            if is_maximal {
                entry.independent_tf += 1;
            }
            entry.heading_sections.insert(sent.section_id);
        }
        ZoneKind::H1 => {
            entry.in_h1 = true;
            entry.total_tf += 1;
            if is_maximal {
                entry.independent_tf += 1;
            }
            entry.heading_sections.insert(sent.section_id);
        }
        ZoneKind::H2 => {
            entry.in_h2 = true;
            entry.total_tf += 1;
            if is_maximal {
                entry.independent_tf += 1;
            }
            entry.heading_sections.insert(sent.section_id);
        }
        ZoneKind::H3 => {
            entry.in_h3 = true;
            entry.total_tf += 1;
            if is_maximal {
                entry.independent_tf += 1;
            }
            entry.heading_sections.insert(sent.section_id);
        }
        ZoneKind::Body => {
            entry.total_tf += 1;
            entry.body_tf += 1;
            if is_maximal {
                entry.independent_tf += 1;
            }
            entry.body_sections.insert(sent.section_id);
        }
        ZoneKind::Emphasis => {
            entry.in_emphasis = true;
        }
        ZoneKind::Anchor => {
            entry.in_anchor = true;
        }
    }

    entry.blocks.insert(sent.block_index);
    entry.sentences.insert(sent.sentence_index);
    if sent.block_index < entry.first_block_index {
        entry.first_block_index = sent.block_index;
    }
    if sent.sentence_index < entry.first_sentence_index {
        entry.first_sentence_index = sent.sentence_index;
    }
    *entry.surface_counts.entry(display).or_insert(0) += 1;

    if is_body_or_heading {
        if slice[0]
            .surface
            .chars()
            .next()
            .map(|c| c.is_lowercase())
            .unwrap_or(false)
        {
            entry.lowercase_surface_count += 1;
        }
        let left = if start > 0 && tagged[start - 1].pos != PosTag::Punct {
            tagged[start - 1].lemma.clone()
        } else {
            "<BOS>".to_string()
        };
        let right = if end < tagged.len() && tagged[end].pos != PosTag::Punct {
            tagged[end].lemma.clone()
        } else {
            "<EOS>".to_string()
        };
        *entry.left_neighbors.entry(left).or_insert(0) += 1;
        *entry.right_neighbors.entry(right).or_insert(0) += 1;

        if has_acro {
            entry.acronym_count += 1;
        }
        if has_mid_cap {
            entry.mid_sentence_cap_count += 1;
        }
    }
}

/// Non-POS fallback candidate generator for languages without a registered `PosTagger` yet
/// (retains Unicode UAX #29 + CJK segmentation plus a single-doc context-diversity stopword guard).
fn extract_fallback_candidates(
    sent: &SentenceTokens,
    lang: &LangInfo,
    candidates: &mut HashMap<String, CandidateStats>,
) {
    let n_toks = sent.norm_tokens.len();
    let is_body_or_heading = !matches!(sent.zone, ZoneKind::Emphasis | ZoneKind::Anchor);
    let max_n = if lang.is_whitespace_delimited { 3 } else { 4 };

    let mut seg_start = 0usize;
    while seg_start < n_toks {
        if sent.is_boundary[seg_start] {
            seg_start += 1;
            continue;
        }
        let mut seg_end = seg_start;
        while seg_end < n_toks && !sent.is_boundary[seg_end] {
            seg_end += 1;
        }

        for start in seg_start..seg_end {
            let max_len = (seg_end - start).min(max_n);
            for len in 1..=max_len {
                let end = start + len;
                let norm_slice = &sent.norm_tokens[start..end];
                let raw_slice = &sent.raw_tokens[start..end];

                if !is_valid_candidate_slice(norm_slice, lang) {
                    continue;
                }

                let canonical = join_tokens(norm_slice, lang);
                let display = join_tokens(raw_slice, lang);

                let entry = candidates.entry(canonical.clone()).or_insert_with(|| CandidateStats {
                    canonical,
                    display: display.clone(),
                    ngram_len: len,
                    tokens: norm_slice.to_vec(),
                    total_tf: 0,
                    independent_tf: 0,
                    body_tf: 0,
                    in_title: false,
                    in_meta_desc: false,
                    in_h1: false,
                    in_h2: false,
                    in_h3: false,
                    in_emphasis: false,
                    in_anchor: false,
                    blocks: HashSet::new(),
                    sentences: HashSet::new(),
                    heading_sections: HashSet::new(),
                    body_sections: HashSet::new(),
                    first_block_index: sent.block_index,
                    first_sentence_index: sent.sentence_index,
                    lead_body_corroborated: false,
                    left_neighbors: HashMap::new(),
                    right_neighbors: HashMap::new(),
                    propn_ratio: 0.0,
                    is_maximal_np: true,
                    distinct_super_phrases: 0,
                    mid_sentence_cap_count: 0,
                    lowercase_surface_count: 0,
                    acronym_count: 0,
                    is_technical: raw_slice.iter().any(|r| is_technical_surface(r)),
                    c_value: 0.0,
                    in_doc_pmi: 0.0,
                    cooccurrence_pagerank: 0.0,
                    local_stopword_likelihood: 0.0,
                    merged_variants: Vec::new(),
                    surface_counts: HashMap::new(),
                });

                match sent.zone {
                    ZoneKind::Title => {
                        entry.in_title = true;
                        entry.total_tf += 1;
                        entry.independent_tf += 1;
                        entry.heading_sections.insert(sent.section_id);
                    }
                    ZoneKind::MetaDescription => {
                        entry.in_meta_desc = true;
                        entry.total_tf += 1;
                        entry.independent_tf += 1;
                        entry.heading_sections.insert(sent.section_id);
                    }
                    ZoneKind::H1 => {
                        entry.in_h1 = true;
                        entry.total_tf += 1;
                        entry.independent_tf += 1;
                        entry.heading_sections.insert(sent.section_id);
                    }
                    ZoneKind::H2 => {
                        entry.in_h2 = true;
                        entry.total_tf += 1;
                        entry.independent_tf += 1;
                        entry.heading_sections.insert(sent.section_id);
                    }
                    ZoneKind::H3 => {
                        entry.in_h3 = true;
                        entry.total_tf += 1;
                        entry.independent_tf += 1;
                        entry.heading_sections.insert(sent.section_id);
                    }
                    ZoneKind::Body => {
                        entry.total_tf += 1;
                        entry.body_tf += 1;
                        entry.independent_tf += 1;
                        entry.body_sections.insert(sent.section_id);
                    }
                    ZoneKind::Emphasis => {
                        entry.in_emphasis = true;
                    }
                    ZoneKind::Anchor => {
                        entry.in_anchor = true;
                    }
                }

                entry.blocks.insert(sent.block_index);
                entry.sentences.insert(sent.sentence_index);
                if sent.block_index < entry.first_block_index {
                    entry.first_block_index = sent.block_index;
                }
                if sent.sentence_index < entry.first_sentence_index {
                    entry.first_sentence_index = sent.sentence_index;
                }
                *entry.surface_counts.entry(display).or_insert(0) += 1;

                if is_body_or_heading {
                    let left = if start > seg_start {
                        sent.norm_tokens[start - 1].clone()
                    } else {
                        "<BOS>".to_string()
                    };
                    let right = if end < seg_end {
                        sent.norm_tokens[end].clone()
                    } else {
                        "<EOS>".to_string()
                    };
                    *entry.left_neighbors.entry(left).or_insert(0) += 1;
                    *entry.right_neighbors.entry(right).or_insert(0) += 1;

                    if lang.has_case {
                        if raw_slice.iter().any(|t| is_acronym_token(t)) {
                            entry.acronym_count += 1;
                        }
                        if !lang.capitalizes_all_nouns
                            && start > seg_start
                            && raw_slice.iter().any(|t| starts_with_uppercase(t))
                        {
                            entry.mid_sentence_cap_count += 1;
                        }
                    }
                }
            }
        }
        seg_start = seg_end + 1;
    }

    // Single-document context-diversity guard for fallback languages (suppresses short,
    // high-frequency, high-neighbor-variety glue words like `und`, `die`, `der`, `في`
    // even when CorpusStats has 0 documents!).
    if lang.is_whitespace_delimited {
        for cand in candidates.values_mut() {
            if cand.ngram_len == 1 && cand.total_tf >= 3 && !cand.in_any_heading() {
                let char_len = cand.canonical.chars().count();
                let dl = cand.left_neighbors.len() as f64;
                let dr = cand.right_neighbors.len() as f64;
                let tf = cand.total_tf as f64;
                let diversity_ratio = (0.5 * (dl + dr)) / tf;
                // Short lowercase words appearing next to almost all unique neighbors are function words
                let short_boost = if char_len <= 4 { 1.0 } else { 0.4 };
                if diversity_ratio >= 0.72 && cand.mid_sentence_cap_count == 0 && cand.acronym_count == 0 {
                    cand.local_stopword_likelihood =
                        (short_boost * ((tf - 2.0) / 5.0).clamp(0.0, 1.0)).clamp(0.0, 0.95);
                }
            }
        }
    }
}

/// Detect parenthetical acronym definitions like `Retrieval-Augmented Generation (RAG)`
/// or `command-line interface (CLI)` and pool the acronym's evidence into the full phrase.
fn merge_inline_acronyms(doc: &ParsedDocument, candidates: &mut HashMap<String, CandidateStats>) {
    let mut pairs: Vec<(String, String)> = Vec::new();

    for block in &doc.blocks {
        let text = &block.text;
        let bytes = text.as_bytes();
        let mut idx = 0;
        while let Some(open_rel) = text[idx..].find('(') {
            let open = idx + open_rel;
            let after_open = open + 1;
            if let Some(close_rel) = text[after_open..].find(')') {
                let close = after_open + close_rel;
                let inside = text[after_open..close].trim();
                if (2..=8).contains(&inside.len())
                    && inside.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
                    && inside.chars().filter(|c| c.is_ascii_uppercase()).count() >= 2
                {
                    let before = text[..open].trim_end();
                    let acro_letters: Vec<char> = inside
                        .chars()
                        .filter(|c| c.is_ascii_uppercase())
                        .collect();
                    let words_before: Vec<&str> = before.split_whitespace().collect();
                    let k = acro_letters.len();
                    let max_ws = words_before.len().min(k);
                    for ws_len in (1..=max_ws).rev() {
                        let tail = &words_before[words_before.len() - ws_len..];
                        let expanded_words: Vec<String> = tail
                            .iter()
                            .flat_map(|w| w.split('-'))
                            .map(|w| {
                                w.trim_matches(|c: char| !c.is_alphanumeric())
                                    .to_lowercase()
                            })
                            .filter(|w| !w.is_empty())
                            .collect();
                        if expanded_words.len() == k
                            && expanded_words
                                .iter()
                                .zip(acro_letters.iter())
                                .all(|(w, a)| {
                                    w.chars().next() == Some(a.to_ascii_lowercase())
                                })
                        {
                            let full_key = tail
                                .iter()
                                .map(|w| {
                                    normalize_token(w.trim_matches(|c: char| {
                                        !c.is_alphanumeric() && c != '-'
                                    }))
                                })
                                .collect::<Vec<_>>()
                                .join(" ");
                            let acro_key = normalize_token(inside);
                            if full_key != acro_key {
                                pairs.push((full_key, acro_key));
                            }
                            break;
                        }
                    }
                }
                idx = close + 1;
            } else {
                break;
            }
            if idx >= bytes.len() {
                break;
            }
        }
    }

    for (full_key, acro_key) in pairs {
        // Match exact OR singular-lemmatized full_key
        let resolved_full = if candidates.contains_key(&full_key) {
            Some(full_key)
        } else {
            full_key
                .strip_suffix('s')
                .filter(|s| candidates.contains_key(*s))
                .map(str::to_string)
        };
        if let Some(fk) = resolved_full {
            if candidates.contains_key(&acro_key) {
                if let Some(acro) = candidates.remove(&acro_key) {
                    if let Some(full) = candidates.get_mut(&fk) {
                        full.total_tf += acro.total_tf;
                        full.independent_tf += acro.independent_tf;
                        full.body_tf += acro.body_tf;
                        full.in_title |= acro.in_title;
                        full.in_meta_desc |= acro.in_meta_desc;
                        full.in_h1 |= acro.in_h1;
                        full.in_h2 |= acro.in_h2;
                        full.in_h3 |= acro.in_h3;
                        full.in_emphasis |= acro.in_emphasis;
                        full.in_anchor |= acro.in_anchor;
                        full.blocks.extend(acro.blocks);
                        full.sentences.extend(acro.sentences);
                        full.heading_sections.extend(acro.heading_sections);
                        full.body_sections.extend(acro.body_sections);
                        full.acronym_count += acro.acronym_count.max(1);
                        full.lead_body_corroborated |= acro.lead_body_corroborated;
                        if !full.merged_variants.contains(&acro.display) {
                            full.merged_variants.push(acro.display);
                        }
                    }
                }
            }
        }
    }
}

/// Resolve unambiguous journalistic proper-noun coreference within a document:
/// when a maximal 2-word proper noun (`Tom Lehman`, `Anthony Goldbloom`, `Sid Sijbrandij`)
/// is introduced once and later referred to only by its trailing surname (`Lehman`,
/// `Goldbloom`, `Sijbrandij`), pool the surname's counts and sentence spread into
/// the full entity name.
///
/// Purely statistical invariants (zero blacklists):
/// 1. Target 2-word proper noun must be a **maximal NP** (`Tom Lehman`, NOT clipped sub-NP
///    `Cloud Platform` inside `Google Cloud Platform`).
/// 2. Trailing token must be capitalized in **100%** of its occurrences across the document
///    (`lowercase_surface_count == 0`) — blocks `"platform"`, `"court"`, `"bank"`, `"company"`
///    automatically across all domains!
/// 3. Unambiguous: maps to exactly one maximal 2-word proper noun in the document.
fn merge_proper_noun_coreferences(candidates: &mut HashMap<String, CandidateStats>) {
    let mut tail_to_full: HashMap<String, Vec<String>> = HashMap::new();
    for (key, cand) in candidates.iter() {
        if cand.ngram_len == 2
            && cand.is_maximal_np
            && cand.propn_ratio >= 0.99
            && cand.lowercase_surface_count == 0
            && cand.acronym_count == 0
            && !cand.is_technical
        {
            if let Some(last_tok) = cand.tokens.last() {
                if last_tok.chars().count() >= 4 {
                    tail_to_full
                        .entry(last_tok.clone())
                        .or_default()
                        .push(key.clone());
                }
            }
        }
    }

    let mut merges: Vec<(String, String)> = Vec::new();
    for (tail, full_keys) in tail_to_full {
        if full_keys.len() == 1 {
            if let Some(short_cand) = candidates.get(&tail) {
                if short_cand.ngram_len == 1
                    && short_cand.propn_ratio >= 0.99
                    && short_cand.lowercase_surface_count == 0
                    && short_cand.acronym_count == 0
                    && short_cand.independent_tf >= 1
                {
                    merges.push((full_keys[0].clone(), tail));
                }
            }
        }
    }

    merges.sort();
    for (full_key, short_key) in merges {
        if let Some(short) = candidates.remove(&short_key) {
            if let Some(full) = candidates.get_mut(&full_key) {
                // Only add the surname's *independent* occurrences (avoid double-counting
                // the occurrence where the surname appeared inside the full name itself!)
                full.total_tf += short.independent_tf;
                full.independent_tf += short.independent_tf;
                full.body_tf += short.body_tf.saturating_sub(full.body_tf.min(1));
                full.in_title |= short.in_title;
                full.in_meta_desc |= short.in_meta_desc;
                full.in_h1 |= short.in_h1;
                full.in_h2 |= short.in_h2;
                full.in_h3 |= short.in_h3;
                full.in_emphasis |= short.in_emphasis;
                full.in_anchor |= short.in_anchor;
                full.blocks.extend(short.blocks);
                full.sentences.extend(short.sentences);
                full.heading_sections.extend(short.heading_sections);
                full.body_sections.extend(short.body_sections);
                full.lead_body_corroborated |= short.lead_body_corroborated;
                full.is_maximal_np = true;
                if !full.merged_variants.contains(&short.display) {
                    full.merged_variants.push(short.display);
                }
            }
        }
    }
}

/// Frantzi et al. C-value + distinct super-phrase counter.
///
/// Crucially uses a gentle length scaling (`1.0` for unigrams, `1.15` for bigrams,
/// `1.25` for trigrams) rather than `log2(len + 1)` so 1-grams like `Kaggle`, `Google`,
/// `competition`, `science` aren't artificially crushed by longer phrases!
fn compute_c_values_and_nesting(candidates: &mut HashMap<String, CandidateStats>) {
    let items: Vec<(String, usize, usize)> = candidates
        .values()
        .map(|c| (c.canonical.clone(), c.ngram_len, c.total_tf))
        .collect();

    let mut nested_stats: HashMap<String, (usize, usize)> = HashMap::new();
    for (long_key, long_len, long_tf) in &items {
        if *long_len <= 1 {
            continue;
        }
        for (short_key, short_len, _) in &items {
            if short_len < long_len && is_subphrase(short_key, long_key) {
                let entry = nested_stats.entry(short_key.clone()).or_insert((0, 0));
                entry.0 += *long_tf;
                entry.1 += 1;
            }
        }
    }

    for (key, cand) in candidates.iter_mut() {
        let len_factor = match cand.ngram_len {
            1 => 1.0,
            2 => 1.15,
            3 => 1.22,
            _ => 1.18,
        };
        let tf = cand.total_tf as f64;
        let (effective_tf, super_count) = match nested_stats.get(key) {
            Some(&(sum_super_tf, count_super)) if count_super > 0 => {
                let avg_super = sum_super_tf as f64 / count_super as f64;
                // Reward terms that either stand independently OR appear across multiple distinct super-phrases!
                let base_eff = (tf - avg_super).max(cand.independent_tf as f64);
                (base_eff, count_super)
            }
            _ => (tf, 0),
        };
        cand.distinct_super_phrases = super_count;
        cand.c_value = (len_factor * effective_tf).ln_1p();
    }
}

fn is_subphrase(short: &str, long: &str) -> bool {
    if short.len() >= long.len() {
        return false;
    }
    if long.contains(' ') {
        let short_parts: Vec<&str> = short.split(' ').collect();
        let long_parts: Vec<&str> = long.split(' ').collect();
        long_parts
            .windows(short_parts.len())
            .any(|w| w == short_parts.as_slice())
    } else {
        long.contains(short)
    }
}

/// Frequency-discounted in-document PMI:
/// Strictly `0.0` for hapax (`tf <= 1`) multi-word phrases so accidental 1-occurrence
/// 3-grams never receive inflated `+6.0` PMI scores over recurring unigrams & bigrams!
fn compute_discounted_in_doc_pmi(
    candidates: &mut HashMap<String, CandidateStats>,
    unigram_counts: &HashMap<String, usize>,
    total_unigrams: usize,
) {
    let n = total_unigrams as f64;
    for cand in candidates.values_mut() {
        if cand.tokens.len() <= 1 || cand.total_tf <= 1 {
            cand.in_doc_pmi = 0.0;
            continue;
        }
        let tf = cand.total_tf as f64;
        let p_phrase = tf / n;
        let mut denom = 1.0;
        for tok in &cand.tokens {
            let c = *unigram_counts.get(tok).unwrap_or(&1) as f64;
            denom *= (c / n).max(1e-9);
        }
        let raw_pmi = (p_phrase / denom.max(1e-12)).max(1e-9).ln();
        let norm = (cand.tokens.len() - 1) as f64;
        // Frequency discount: `tf=2` gets ~0.41x, `tf=3` gets ~0.52x, `tf=6` gets ~0.64x
        let freq_discount = tf.ln() / (1.0 + tf.ln());
        cand.in_doc_pmi = ((raw_pmi / norm) * freq_discount).clamp(-3.0, 6.0);
    }
}

/// Sentence-level undirected co-occurrence graph PageRank across candidates sharing sentences.
/// Works identically on 1-paragraph plain-text news articles and multi-section HTML pages.
fn compute_cooccurrence_pagerank(candidates: &mut HashMap<String, CandidateStats>) {
    let mut keys: Vec<String> = candidates.keys().cloned().collect();
    keys.sort_by(|a, b| {
        let ca = &candidates[a];
        let cb = &candidates[b];
        (cb.total_tf + cb.sentences.len() * 2)
            .cmp(&(ca.total_tf + ca.sentences.len() * 2))
            .then_with(|| a.cmp(b))
    });
    keys.truncate(160);
    let m = keys.len();
    if m == 0 {
        return;
    }

    let mut sent_to_cands: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, key) in keys.iter().enumerate() {
        for &s in &candidates[key].sentences {
            sent_to_cands.entry(s).or_default().push(i);
        }
    }

    let mut adj: Vec<HashMap<usize, f64>> = vec![HashMap::new(); m];
    for cands_in_sent in sent_to_cands.values() {
        let slice = if cands_in_sent.len() > 50 {
            &cands_in_sent[..50]
        } else {
            cands_in_sent.as_slice()
        };
        for (idx_a, &a) in slice.iter().enumerate() {
            for &b in &slice[idx_a + 1..] {
                *adj[a].entry(b).or_insert(0.0) += 1.0;
                *adj[b].entry(a).or_insert(0.0) += 1.0;
            }
        }
    }

    let out_weight: Vec<f64> = adj.iter().map(|nbrs| nbrs.values().sum::<f64>()).collect();
    let mut pr = vec![1.0 / m as f64; m];
    let damping = 0.85;
    let base = (1.0 - damping) / m as f64;

    for _ in 0..12 {
        let mut next = vec![base; m];
        for i in 0..m {
            if out_weight[i] > 0.0 {
                let share = damping * pr[i] / out_weight[i];
                for (&j, &w) in &adj[i] {
                    next[j] += share * w;
                }
            }
        }
        pr = next;
    }

    let scale = m as f64;
    for (i, key) in keys.into_iter().enumerate() {
        if let Some(c) = candidates.get_mut(&key) {
            c.cooccurrence_pagerank = (pr[i] * scale).ln_1p();
        }
    }
}

/// Pure grammatical determiner-quantifiers that Penn Treebank tags `JJ`
/// (never lexical domain adjectives). Domain-specific filler words are handled
/// purely via data-driven `CorpusStats` IDF/RIDF instead of blacklists.
fn is_generic_determiner_adj(lemma: &str) -> bool {
    matches!(
        lemma,
        "many" | "much" | "more" | "most" | "few" | "fewer" | "several" | "other" | "another"
            | "such" | "same" | "own" | "certain" | "various" | "first" | "second" | "third"
            | "next" | "last"
    )
}

/// Job/role title prefixes that shouldn't be glued onto a person's proper name
/// (`co-founder CEO Anthony Goldbloom` -> `Anthony Goldbloom`, `chief economist Hal Varian` -> `Hal Varian`).
fn is_role_title_noun(lemma: &str) -> bool {
    matches!(
        lemma,
        "ceo"
            | "cto"
            | "cfo"
            | "coo"
            | "founder"
            | "co-founder"
            | "cofounder"
            | "chief"
            | "economist"
            | "president"
            | "director"
            | "manager"
            | "spokesperson"
            | "chairman"
            | "minister"
            | "chancellor"
            | "professor"
            | "analyst"
    )
}



/// Fallback tokenizer for whitespace-delimited scripts without a `PosTagger`.
pub fn tokenize_spaced_text(text: &str) -> (Vec<String>, Vec<String>, Vec<bool>) {
    let mut raw_tokens = Vec::new();
    let mut norm_tokens = Vec::new();
    let mut is_boundary = Vec::new();

    for ws_chunk in text.split_whitespace() {
        let (leading, core, trailing) = trim_outer_punct(ws_chunk);

        if !leading.is_empty() && contains_hard_boundary(leading) {
            push_boundary(&mut raw_tokens, &mut norm_tokens, &mut is_boundary);
        }

        if !core.is_empty() {
            if is_preserved_technical_token(core) {
                raw_tokens.push(core.to_string());
                norm_tokens.push(normalize_token(core));
                is_boundary.push(false);
            } else {
                for piece in core.split_word_bounds() {
                    if piece.trim().is_empty() {
                        continue;
                    }
                    if is_word_piece(piece) {
                        raw_tokens.push(piece.to_string());
                        norm_tokens.push(normalize_token(piece));
                        is_boundary.push(false);
                    } else if contains_hard_boundary(piece) {
                        push_boundary(&mut raw_tokens, &mut norm_tokens, &mut is_boundary);
                    }
                }
            }
        }

        if !trailing.is_empty() && contains_hard_boundary(trailing) {
            push_boundary(&mut raw_tokens, &mut norm_tokens, &mut is_boundary);
        }
    }

    (raw_tokens, norm_tokens, is_boundary)
}

/// Fallback tokenizer for unsegmented scripts (Chinese, Japanese, Thai).
pub fn tokenize_unsegmented_text(text: &str) -> (Vec<String>, Vec<String>, Vec<bool>) {
    let mut raw_tokens = Vec::new();
    let mut norm_tokens = Vec::new();
    let mut is_boundary = Vec::new();

    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            push_boundary(&mut raw_tokens, &mut norm_tokens, &mut is_boundary);
            i += 1;
            continue;
        }
        if ch.is_ascii_alphanumeric() {
            let start = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric()
                    || matches!(chars[i], '-' | '_' | '+' | '/' | '.' | '#'))
            {
                i += 1;
            }
            let slice: String = chars[start..i].iter().collect();
            let (_, core, _) = trim_outer_punct(&slice);
            if !core.is_empty() {
                raw_tokens.push(core.to_string());
                norm_tokens.push(normalize_token(core));
                is_boundary.push(false);
            }
            continue;
        }
        if is_katakana(ch) {
            let start = i;
            while i < chars.len() && (is_katakana(chars[i]) || chars[i] == 'ー') {
                i += 1;
            }
            let span: String = chars[start..i].iter().collect();
            raw_tokens.push(span.clone());
            norm_tokens.push(span);
            is_boundary.push(false);
            continue;
        }
        if is_unsegmented_char(ch) {
            if is_hiragana(ch) {
                push_boundary(&mut raw_tokens, &mut norm_tokens, &mut is_boundary);
            } else {
                let s = ch.to_string();
                raw_tokens.push(s.clone());
                norm_tokens.push(s);
                is_boundary.push(false);
            }
            i += 1;
            continue;
        }
        if ch.is_alphabetic() || ch.is_numeric() {
            let start = i;
            while i < chars.len() && (chars[i].is_alphabetic() || chars[i].is_numeric()) {
                i += 1;
            }
            let span: String = chars[start..i].iter().collect();
            raw_tokens.push(span.clone());
            norm_tokens.push(normalize_token(&span));
            is_boundary.push(false);
            continue;
        }
        push_boundary(&mut raw_tokens, &mut norm_tokens, &mut is_boundary);
        i += 1;
    }

    (raw_tokens, norm_tokens, is_boundary)
}

fn shannon_entropy(counts: &HashMap<String, usize>) -> f64 {
    let total: usize = counts.values().sum();
    if total == 0 {
        return 0.0;
    }
    let total_f = total as f64;
    let mut h = 0.0;
    for &c in counts.values() {
        if c > 0 {
            let p = c as f64 / total_f;
            h -= p * p.log2();
        }
    }
    h
}

fn join_tokens(tokens: &[String], lang: &LangInfo) -> String {
    if lang.is_whitespace_delimited {
        tokens.join(" ")
    } else {
        let mut out = String::new();
        for (i, t) in tokens.iter().enumerate() {
            if i > 0 {
                let prev_ascii = tokens[i - 1]
                    .chars()
                    .last()
                    .map(|c| c.is_ascii_alphanumeric())
                    .unwrap_or(false);
                let cur_ascii = t
                    .chars()
                    .next()
                    .map(|c| c.is_ascii_alphanumeric())
                    .unwrap_or(false);
                if prev_ascii && cur_ascii {
                    out.push(' ');
                }
            }
            out.push_str(t);
        }
        out
    }
}

fn is_valid_candidate_slice(tokens: &[String], lang: &LangInfo) -> bool {
    if tokens.is_empty() {
        return false;
    }
    if tokens
        .iter()
        .all(|t| t.chars().all(|c| c.is_numeric() || !c.is_alphanumeric()))
    {
        return false;
    }
    if lang.is_whitespace_delimited {
        if tokens.len() == 1 && tokens[0].chars().count() < 2 {
            return false;
        }
        if tokens.len() > 1
            && (tokens.first().unwrap().chars().count() < 2
                || tokens.last().unwrap().chars().count() < 2)
        {
            return false;
        }
    } else {
        let total_chars: usize = tokens.iter().map(|t| t.chars().count()).sum();
        if total_chars < 2 {
            return false;
        }
    }
    true
}

fn push_boundary(raw: &mut Vec<String>, norm: &mut Vec<String>, boundary: &mut Vec<bool>) {
    if boundary.last().copied() != Some(true) {
        raw.push(String::new());
        norm.push(String::new());
        boundary.push(true);
    }
}

fn trim_outer_punct(s: &str) -> (&str, &str, &str) {
    let start = s
        .find(|c: char| c.is_alphanumeric())
        .unwrap_or(s.len());
    let rest = &s[start..];
    let end = rest
        .rfind(|c: char| c.is_alphanumeric() || matches!(c, '+' | '#'))
        .map(|i| i + rest[i..].chars().next().map(char::len_utf8).unwrap_or(0))
        .unwrap_or(0);
    (&s[..start], &rest[..end], &rest[end..])
}

fn contains_hard_boundary(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c,
            '.' | ',' | ';' | ':' | '!' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '“'
                | '”' | '—' | '–' | '|' | '。' | '、' | '，' | '；' | '：' | '！' | '？' | '（'
                | '）' | '「' | '」' | '『' | '』' | '؟' | '،'
        )
    })
}

fn is_word_piece(s: &str) -> bool {
    s.chars().any(|c| c.is_alphanumeric())
}

fn is_preserved_technical_token(s: &str) -> bool {
    let has_alpha = s.chars().any(|c| c.is_alphabetic());
    if !has_alpha {
        return false;
    }
    let has_tech_sym = s.chars().any(|c| matches!(c, '+' | '#' | '/' | '_' | '-'));
    let has_digit = s.chars().any(|c| c.is_ascii_digit());
    if has_tech_sym && s.chars().count() <= 32 {
        if s.contains("://") || s.matches('/').count() > 2 || s.matches('-').count() > 3 {
            return false;
        }
        return true;
    }
    if has_digit && s.chars().count() <= 24 && !s.contains("://") {
        return true;
    }
    false
}

pub fn normalize_token(s: &str) -> String {
    s.to_lowercase()
}

fn is_acronym_token(s: &str) -> bool {
    let alpha_count = s.chars().filter(|c| c.is_alphabetic()).count();
    alpha_count >= 2 && s.chars().all(|c| !c.is_alphabetic() || c.is_uppercase())
}

fn starts_with_uppercase(s: &str) -> bool {
    s.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
}

fn is_technical_surface(s: &str) -> bool {
    let has_alpha = s.chars().any(|c| c.is_alphabetic());
    let has_digit = s.chars().any(|c| c.is_ascii_digit());
    let has_sym = s.chars().any(|c| matches!(c, '+' | '#' | '/' | '_' | '-'));
    let has_internal_camel = s.chars().skip(1).any(|c| c.is_uppercase())
        && s.chars().any(|c| c.is_lowercase());
    has_alpha && (has_digit || has_sym || has_internal_camel)
}

fn is_hiragana(ch: char) -> bool {
    (0x3040..=0x309F).contains(&(ch as u32))
}

fn is_katakana(ch: char) -> bool {
    (0x30A0..=0x30FF).contains(&(ch as u32))
}
