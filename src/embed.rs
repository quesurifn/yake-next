use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use crate::tokenize::CandidateStats;

/// Pluggable text embedding interface.
///
/// Works both offline with [`CharNgramEmbedder`] (zero external weights, fast,
/// handles morphological overlap across any Unicode script) and with optional
/// static multilingual transformer distillations via [`Model2VecEmbedder`]
/// (`--features model2vec`, e.g., `minishlab/potion-multilingual-128M`).
pub trait Embedder: Send + Sync {
    fn dim(&self) -> usize;
    fn embed_batch(&self, texts: &[&str]) -> Vec<Vec<f32>>;

    fn embed_one(&self, text: &str) -> Vec<f32> {
        self.embed_batch(&[text])
            .into_iter()
            .next()
            .unwrap_or_else(|| vec![0.0; self.dim()])
    }
}

/// Thread-safe caching wrapper around any [`Embedder`].
/// Because candidate phrases follow a Zipfian distribution across a corpus,
/// caching eliminates most repeated candidate encoding work.
pub struct CachedEmbedder {
    inner: Arc<dyn Embedder>,
    cache: RwLock<HashMap<String, Vec<f32>>>,
    max_entries: usize,
}

impl CachedEmbedder {
    pub fn new(inner: Arc<dyn Embedder>, max_entries: usize) -> Self {
        Self {
            inner,
            cache: RwLock::new(HashMap::new()),
            max_entries: max_entries.max(256),
        }
    }
}

impl Embedder for CachedEmbedder {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn embed_batch(&self, texts: &[&str]) -> Vec<Vec<f32>> {
        let mut results: Vec<Option<Vec<f32>>> = vec![None; texts.len()];
        let mut missing_indices: Vec<usize> = Vec::new();
        let mut missing_texts: Vec<&str> = Vec::new();

        {
            let guard = self.cache.read().unwrap();
            for (i, &t) in texts.iter().enumerate() {
                if let Some(vec) = guard.get(t) {
                    results[i] = Some(vec.clone());
                } else {
                    missing_indices.push(i);
                    missing_texts.push(t);
                }
            }
        }

        if !missing_texts.is_empty() {
            let computed = self.inner.embed_batch(&missing_texts);
            let mut guard = self.cache.write().unwrap();
            if guard.len() + computed.len() > self.max_entries {
                guard.clear();
            }
            for ((idx, &txt), emb) in missing_indices
                .into_iter()
                .zip(missing_texts.iter())
                .zip(computed.into_iter())
            {
                // Only cache reasonably short candidate strings (avoid caching huge doc bodies)
                if txt.len() <= 128 {
                    guard.insert(txt.to_string(), emb.clone());
                }
                results[idx] = Some(emb);
            }
        }

        results
            .into_iter()
            .map(|opt| opt.unwrap_or_else(|| vec![0.0; self.dim()]))
            .collect()
    }
}

/// Pure-Rust, zero-dependency, language-agnostic character n-gram & word hash embedder.
///
/// Uses signed random feature hashing over Unicode character 2..=5-grams and
/// sub-tokens, L2-normalized. Handles morphological variants (`model`/`models`,
/// `Haus`/`Häuser`, `最適化`/`最適化手法`, Arabic root stems) across every script
/// without any external model download.
#[derive(Debug, Clone)]
pub struct CharNgramEmbedder {
    dim: usize,
}

impl Default for CharNgramEmbedder {
    fn default() -> Self {
        Self::new(256)
    }
}

impl CharNgramEmbedder {
    pub fn new(dim: usize) -> Self {
        Self { dim: dim.max(64) }
    }

    fn encode_single(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dim];
        let lower = text.to_lowercase();
        let chars: Vec<char> = lower.chars().collect();
        if chars.is_empty() {
            return vec;
        }

        // 1. Word-level hashes (higher weight for exact lexical overlap)
        for tok in lower.split(|c: char| !c.is_alphanumeric()) {
            if tok.chars().count() >= 2 {
                add_hashed_feature(&mut vec, tok.as_bytes(), 2.0);
            }
        }

        // 2. Character n-grams (2..=5) with boundary markers for morphological robustness
        //    (works seamlessly for inflected European languages, Arabic, and CJK compounds)
        let mut padded: Vec<char> = Vec::with_capacity(chars.len() + 2);
        padded.push('^');
        for &c in &chars {
            if !c.is_whitespace() {
                padded.push(c);
            } else if padded.last().copied() != Some(' ') {
                padded.push(' ');
            }
        }
        padded.push('$');

        let mut buf = String::with_capacity(24);
        for n in [2usize, 3, 4, 5] {
            if padded.len() < n {
                continue;
            }
            let weight = match n {
                2 => 0.55,
                3 => 1.0,
                4 => 1.15,
                _ => 0.9,
            };
            for window in padded.windows(n) {
                if window.iter().all(|c| *c == ' ' || *c == '^' || *c == '$') {
                    continue;
                }
                buf.clear();
                for &c in window {
                    buf.push(c);
                }
                add_hashed_feature(&mut vec, buf.as_bytes(), weight);
            }
        }

        l2_normalize(&mut vec);
        vec
    }
}

impl Embedder for CharNgramEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed_batch(&self, texts: &[&str]) -> Vec<Vec<f32>> {
        texts.iter().map(|t| self.encode_single(t)).collect()
    }
}

/// Optional static multilingual embedding model powered by `model2vec-rs`
/// (e.g., `minishlab/potion-multilingual-128M`, distilled from `bge-m3`).
#[cfg(feature = "model2vec")]
pub struct Model2VecEmbedder {
    model: model2vec_rs::model::StaticModel,
    dim: usize,
}

#[cfg(feature = "model2vec")]
impl Model2VecEmbedder {
    pub fn from_pretrained(model_id: &str) -> Result<Self, crate::types::YakeNextError> {
        let model = model2vec_rs::model::StaticModel::from_pretrained(model_id, None, None, None)
            .map_err(|e| crate::types::YakeNextError::Embedding(e.to_string()))?;
        let probe = model.encode(&["probe".to_string()]);
        let dim = probe.first().map(|v| v.len()).unwrap_or(256);
        Ok(Self { model, dim })
    }
}

#[cfg(feature = "model2vec")]
impl Embedder for Model2VecEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed_batch(&self, texts: &[&str]) -> Vec<Vec<f32>> {
        let owned: Vec<String> = texts.iter().map(|s| (*s).to_string()).collect();
        let mut embs = self.model.encode(&owned);
        for v in &mut embs {
            l2_normalize(v);
        }
        embs
    }
}

/// MDERank-inspired masked-document embedding shift (`1 - cosine(doc, doc_without_cand)`).
///
/// For static/additive embeddings, removing a candidate's weighted contribution from the
/// document vector approximates how much the document's meaning shifts when that phrase is
/// masked out — in O(dim) time with zero extra model passes!
pub fn masked_doc_shift(
    doc_emb: &[f32],
    cand_emb: &[f32],
    cand_tf: usize,
    total_doc_tokens: usize,
) -> f64 {
    if doc_emb.is_empty() || doc_emb.len() != cand_emb.len() {
        return 0.0;
    }
    let alpha = ((cand_tf as f64) / (total_doc_tokens.max(10) as f64) * 3.0).clamp(0.02, 0.45) as f32;
    let mut masked = vec![0.0f32; doc_emb.len()];
    for i in 0..doc_emb.len() {
        masked[i] = doc_emb[i] - alpha * cand_emb[i];
    }
    l2_normalize(&mut masked);
    (1.0 - cosine_similarity(doc_emb, &masked)).clamp(0.0, 2.0)
}

/// Semantic variant pooling: merges morphologically similar or synonymous candidates
/// whose embeddings exceed `similarity_threshold` (e.g., `model`/`models`, `Haus`/`Häuser`,
/// or `k8s`/`kubernetes` under Model2Vec), summing their lexical/DOM/block evidence onto
/// a single canonical representative.
pub fn pool_semantic_variants(
    candidates: Vec<(CandidateStats, Vec<f32>)>,
    similarity_threshold: f64,
) -> Vec<(CandidateStats, Vec<f32>)> {
    if candidates.len() <= 1 || similarity_threshold >= 0.999 {
        return candidates;
    }

    // Sort strongest / cleanest representatives first so minor inflections merge into them
    let mut ordered = candidates;
    ordered.sort_by(|(a, _), (b, _)| {
        let sa = (a.total_tf * 3)
            + (a.blocks.len() * 4)
            + if a.in_any_heading() { 5 } else { 0 }
            + a.ngram_len;
        let sb = (b.total_tf * 3)
            + (b.blocks.len() * 4)
            + if b.in_any_heading() { 5 } else { 0 }
            + b.ngram_len;
        sb.cmp(&sa)
            .then_with(|| a.display.cmp(&b.display))
            .then_with(|| a.canonical.cmp(&b.canonical))
    });

    let mut clusters: Vec<(CandidateStats, Vec<f32>)> = Vec::with_capacity(ordered.len());

    for (cand, emb) in ordered {
        let target_idx = clusters.iter().position(|(rep, rep_emb)| {
            let sim = cosine_similarity(&emb, rep_emb);
            sim >= similarity_threshold
                && (cand.ngram_len as isize - rep.ngram_len as isize).abs() <= 1
                && (sim >= 0.92 || shares_stem_or_subword(&cand.canonical, &rep.canonical))
        });

        if let Some(idx) = target_idx {
            let (rep, _) = &mut clusters[idx];
            rep.total_tf += cand.total_tf;
            rep.independent_tf += cand.independent_tf;
            rep.body_tf += cand.body_tf;
            rep.in_title |= cand.in_title;
            rep.in_meta_desc |= cand.in_meta_desc;
            rep.in_h1 |= cand.in_h1;
            rep.in_h2 |= cand.in_h2;
            rep.in_h3 |= cand.in_h3;
            rep.in_emphasis |= cand.in_emphasis;
            rep.in_anchor |= cand.in_anchor;
            rep.blocks.extend(cand.blocks);
            rep.sentences.extend(cand.sentences);
            rep.heading_sections.extend(cand.heading_sections);
            rep.body_sections.extend(cand.body_sections);
            rep.lead_body_corroborated |= cand.lead_body_corroborated;
            rep.propn_ratio = rep.propn_ratio.max(cand.propn_ratio);
            rep.is_maximal_np |= cand.is_maximal_np;
            rep.acronym_count += cand.acronym_count;
            rep.mid_sentence_cap_count += cand.mid_sentence_cap_count;
            rep.c_value = rep.c_value.max(cand.c_value);
            rep.cooccurrence_pagerank = rep.cooccurrence_pagerank.max(cand.cooccurrence_pagerank);
            if rep.display != cand.display && !rep.merged_variants.contains(&cand.display) {
                rep.merged_variants.push(cand.display);
            }
            for v in cand.merged_variants {
                if !rep.merged_variants.contains(&v) {
                    rep.merged_variants.push(v);
                }
            }
        } else {
            clusters.push((cand, emb));
        }
    }

    clusters
}

/// Metadata passed into Topic-Cluster / MMR selection so:
/// 1. Overlapping variations of one concept (`data science`, `data science community`,
///    `data`, `community`) collapse into **one** topic cluster and pick the single best
///    canonical phrase (1 slot per concept, TopicRank / MultipartiteRank style!).
/// 2. Distinct named entities (`Google` vs `Google Cloud Platform`, `Spotify` vs
///    `Behind the Lyrics`) stay separate and can coexist cleanly!
#[derive(Debug, Clone)]
pub struct MmrCandidate<T> {
    pub item: T,
    pub score: f64,
    pub embedding: Vec<f32>,
    pub canonical: String,
    pub independent_tf: usize,
    pub distinct_super_phrases: usize,
    pub propn_ratio: f64,
    pub is_maximal_np: bool,
    pub source_idf: f64,
}

/// TopicRank-inspired 1-per-concept clustering + MMR diversity selection.
///
/// Groups overlapping/synonymous candidates into topical clusters, ranks each cluster
/// by its strongest concept score, picks the single cleanest canonical representative
/// per cluster (retaining its calibrated `[0, 1]` intrinsic relevance probability), and
/// allows a distinct multi-word named entity (`Google Cloud Platform`) to coexist with
/// its parent entity (`Google`).
pub fn select_mmr<T>(
    items: Vec<MmrCandidate<T>>,
    top_k: usize,
    lambda: f64,
) -> Vec<(T, f64)> {
    if items.is_empty() || top_k == 0 {
        return Vec::new();
    }
    let lambda = lambda.clamp(0.0, 1.0);

    // 1. Sort candidates by calibrated intrinsic relevance score descending
    let mut ordered = items;
    ordered.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.canonical.cmp(&b.canonical))
    });

    // 2. Partition candidates into concept clusters (single-linkage with distinct-entity guard)
    let mut clusters: Vec<Vec<MmrCandidate<T>>> = Vec::new();
    for cand in ordered {
        let cluster_idx = clusters.iter().position(|cl| {
            cl.iter()
                .any(|member| same_concept_cluster(&cand, member))
        });
        if let Some(idx) = cluster_idx {
            clusters[idx].push(cand);
        } else {
            clusters.push(vec![cand]);
        }
    }

    // 3. Pick the single best canonical representative per concept cluster:
    //    - Score each member by its calibrated relevance + a small preference for
    //      specific multi-word NPs over bare low-IDF anaphoric nouns (`media company` > `company`).
    //    - Preserve the chosen representative's TRUE calibrated `[0, 1]` score!
    let mut reps: Vec<MmrCandidate<T>> = Vec::with_capacity(clusters.len());
    for cluster in clusters {
        let cluster_peak_score = cluster
            .iter()
            .map(|c| c.score)
            .fold(0.0f64, f64::max);

        let best = cluster
            .into_iter()
            .max_by(|a, b| {
                let ra = representative_quality(a, cluster_peak_score);
                let rb = representative_quality(b, cluster_peak_score);
                ra.total_cmp(&rb)
                    .then_with(|| b.canonical.cmp(&a.canonical))
            })
            .unwrap();
        reps.push(best);
    }

    // 4. Final lightweight MMR over cluster representatives to ensure broad topical spread
    let mut remaining: Vec<Option<MmrCandidate<T>>> = reps.into_iter().map(Some).collect();
    let mut selected_embs: Vec<Vec<f32>> = Vec::with_capacity(top_k);
    let mut out: Vec<(T, f64)> = Vec::with_capacity(top_k);

    for _ in 0..top_k {
        let mut best_idx = None;
        let mut best_mmr = f64::NEG_INFINITY;

        for (i, slot) in remaining.iter().enumerate() {
            let Some(cand) = slot else {
                continue;
            };
            let max_sim = selected_embs
                .iter()
                .map(|se| cosine_similarity(&cand.embedding, se).max(0.0))
                .fold(0.0f64, f64::max);

            let mmr = lambda * cand.score - (1.0 - lambda) * max_sim;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_idx = Some(i);
            }
        }

        match best_idx {
            Some(idx) => {
                let chosen = remaining[idx].take().unwrap();
                selected_embs.push(chosen.embedding);
                out.push((chosen.item, chosen.score));
            }
            None => break,
        }
    }

    out
}

/// True if two candidates represent overlapping variations of the SAME concept
/// (and therefore should share 1 slot instead of eating 2–4 slots in top-10).
///
/// Explicitly protects **co-hyponyms / contrasting siblings** (phrases sharing a head
/// noun with disjoint modifiers like `Type 1 diabetes` vs `Type 2 diabetes`, `read latency`
/// vs `write latency`, `public key` vs `private key`, `lung cancer` vs `breast cancer`)
/// because distributional embeddings assign artificially high cosine (~0.88–0.94) to antonyms.
fn same_concept_cluster<T>(a: &MmrCandidate<T>, b: &MmrCandidate<T>) -> bool {
    let a_in_b = is_token_subphrase(&a.canonical, &b.canonical);
    let b_in_a = is_token_subphrase(&b.canonical, &a.canonical);

    // 1. Strict containment (A ⊂ B): e.g. `data science` ⊂ `data science community`,
    //    `company` ⊂ `media company`, `Reed-Solomon parity` ⊂ `Reed-Solomon parity shards`.
    if a_in_b || b_in_a {
        let (shorter, longer) = if a_in_b { (a, b) } else { (b, a) };

        // Exception: allow a standalone proper noun (`Google`) AND a distinct multi-word
        // proper-noun product/entity (`Google Cloud Platform`) to occupy separate slots!
        if shorter.propn_ratio >= 0.9
            && shorter.independent_tf >= 2
            && longer.propn_ratio >= 0.9
            && longer.canonical.split(' ').count() >= 3
        {
            return false;
        }
        return true;
    }

    // 2. Co-hyponym / Contrasting-Modifier Guard:
    //    If two multi-word phrases share the same head noun (or trailing 2-word head)
    //    with different modifiers, they are contrasting sibling concepts — NEVER merge!
    if are_contrasting_siblings(&a.canonical, &b.canonical) {
        return false;
    }

    // 3. True semantic synonymy (`k8s` <-> `Kubernetes`, `cost reduction` <-> `lowering expenses`):
    let sim = cosine_similarity(&a.embedding, &b.embedding);
    if sim >= 0.84 {
        // Keep two distinct pure proper-noun entities separate (`GitLab` vs `GitHub`,
        // `Khosla Ventures` vs `Index Ventures`)
        let both_distinct_propn = a.propn_ratio >= 0.85
            && b.propn_ratio >= 0.85
            && !is_pure_propn_variant(&a.canonical, &b.canonical);
        if !both_distinct_propn {
            return true;
        }
    }

    false
}

/// True when two multi-word phrases share the same head noun (last token) but have
/// distinct non-empty modifiers — e.g.:
/// - `type 1 diabetes` vs `type 2 diabetes`
/// - `systolic blood pressure` vs `diastolic blood pressure`
/// - `lung cancer` vs `breast cancer`
/// - `read latency` vs `write latency`
/// - `public key` vs `private key`
/// - `gross margin` vs `operating margin`
/// - `civil liability` vs `criminal liability`
pub fn are_contrasting_siblings(a: &str, b: &str) -> bool {
    let ta: Vec<&str> = a.split_whitespace().collect();
    let tb: Vec<&str> = b.split_whitespace().collect();
    if ta.len() < 2 || tb.len() < 2 {
        return false;
    }
    if ta.last() != tb.last() {
        return false;
    }
    // Same head noun; check whether modifiers differ
    let mod_a = &ta[..ta.len() - 1];
    let mod_b = &tb[..tb.len() - 1];
    mod_a != mod_b
}

fn is_pure_propn_variant(a: &str, b: &str) -> bool {
    a == b || shares_stem_or_subword(a, b)
}

/// Choose the cleanest canonical representative inside a concept cluster:
/// favors high calibrated score, specificity (`source_idf`), maximal NPs, and
/// avoids letting a bare low-IDF anaphoric noun (`company`, `community`, `data`)
/// override a crisp specific compound (`media company`, `data science`) if the compound
/// is within reasonable score range of the cluster peak.
fn representative_quality<T>(c: &MmrCandidate<T>, cluster_peak: f64) -> f64 {
    let mut q = c.score;
    // Prefer complete maximal NPs over clipped sub-fragments (`Google Cloud Platform` > `Cloud Platform`)
    if c.is_maximal_np {
        q += 0.09;
    }
    // Prefer specific compounds over bare generic low-IDF nouns (`media company` > `company`, `data science` > `data`)
    let word_count = c.canonical.split(' ').count();
    if word_count == 1 && c.source_idf < 1.8 && c.propn_ratio < 0.5 {
        q -= 0.14;
    }
    // Prefer concise 2–3 word maximal phrases over sprawling 4+ word chains when scores are close
    if (2..=3).contains(&word_count) && c.is_maximal_np && c.score >= cluster_peak - 0.15 {
        q += 0.04;
    }
    if word_count >= 4 {
        q -= 0.05;
    }
    q
}

fn is_token_subphrase(short: &str, long: &str) -> bool {
    if short.len() >= long.len() {
        return false;
    }
    if long.contains(' ') {
        let sp: Vec<&str> = short.split(' ').collect();
        let lp: Vec<&str> = long.split(' ').collect();
        lp.windows(sp.len()).any(|w| w == sp.as_slice())
    } else {
        long.contains(short)
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

pub fn l2_normalize(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-9 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

fn shares_stem_or_subword(a: &str, b: &str) -> bool {
    let ca: Vec<char> = a.chars().collect();
    let cb: Vec<char> = b.chars().collect();
    let common_prefix = ca.iter().zip(cb.iter()).take_while(|(x, y)| x == y).count();
    let min_len = ca.len().min(cb.len()).max(1);
    common_prefix * 3 >= min_len * 2 || a.contains(b) || b.contains(a)
}

/// Fast FNV-1a 64-bit hash with signed projection into `vec`.
fn add_hashed_feature(vec: &mut [f32], bytes: &[u8], weight: f32) {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let idx = (h as usize) % vec.len();
    let sign = if (h >> 63) == 0 { 1.0f32 } else { -1.0f32 };
    vec[idx] += sign * weight;
}
