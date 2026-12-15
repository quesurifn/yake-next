# `yake-next`

An HTML-aware, corpus-informed, stopword-free, cross-document calibrated `[0, 1]` keyphrase extractor in pure Rust—built as a principled improvement over YAKE.

Users can choose **either** operating mode out of the box (or train on their own corpus):
- **Zero-Shot Mode (`Extractor::new`)** — zero pretrained weights, zero stopword lists, zero network access; instant high-recall noun-phrase & entity extraction with `CharNgramEmbedder`.
- **Pretrained GBRT Mode (`Extractor::pretrained_en`)** — ships a 118-tree Histogram GBRT trained on dense human-annotated corpora (`Inspec`, `DUC-2001`, `SemEval-2017`, `SemEval-2010`) + a 3,669-doc empirical multi-domain background corpus (`ECE = 0.0063`). Pair with optional `--features model2vec` (`minishlab/potion-base-8M`) for **2.3×–9.7× `yake-rust` F1@5** across 6 real public benchmarks.

---

## Why Not Just YAKE?

YAKE is fast and dependency-free, but it breaks down on:
1. **Unbounded, inverted, uncalibrated scores** — no global threshold across documents, cannot abstain on 404/cookie/login pages.
2. **Sliding n-grams + stopword lists** — leaks verb fragments (`acquiring data science`, `Anthony Goldbloom declined`, `Genius quietly laid`) and forces callers to guess a `max_ngram` cap.
3. **HTML boilerplate & missing structural signals** — navbars, footers, and cookie banners dominate flat-text extraction; early-position decay buries late topics.
4. **Single-document blind spots** — no empirical `(language, SourceType)` IDF/RIDF to suppress domain boilerplate without brittle stopword lists.
5. **No real semantics or concept deduplication** — emits 4–5 variations of one concept (`data science`, `data science community`, `data`, `science`) instead of distinct topics.

---

## Architecture: Identical Base Algorithm + Additive HTML Refinement

`yake-next` runs the **exact same universal base algorithm** on structured HTML and unstructured plain text, and layers HTML structure strictly as an **additive residual refinement** in log-odds space:

```text
z_final(k, d) = z_base(x_text) + I[has_html] * Δ_html(z_base, x_html, x_corroboration)
p_calibrated  = Calibrator[source_type, has_html](z_final)  ∈ [0.0, 1.0]
```

- **POS-Guided NP Chunking + Head-Noun Decomposition:** Uses `english-pos-tagger` behind a Universal Dependencies `PosTagger` trait (zero stopword lists, no `max_ngram` knob, left-context `VBG + NOUN` syntactic guard, technical token preservation for `HTTP/3`/`C++`/`CVE-2026-1234`, inline acronym linking, and statistical proper-noun coreference).
- **Retained YAKE Signals + Corpus IDF/RIDF:** Keeps YAKE's three strongest ideas (`sentence_spread`, `local_context_focus`, `rel_zscore_tf`), adds Frantzi C-value, frequency-discounted PMI, sentence-level co-occurrence PageRank, and hierarchical per-`(language, SourceType)` empirical IDF/RIDF.
- **Semantic Embeddings + Co-Hyponym-Safe Concept Clustering:** Built-in offline `CharNgramEmbedder` or optional `Model2VecEmbedder` (`--features model2vec`), O(d) MDERank masked-document shift, and TopicRank-style 1-per-concept MMR that collapses nested variants (`data science` ⊂ `data science community`) while protecting contrasting siblings (`Type 1 diabetes` vs `Type 2 diabetes`, `read latency` vs `write latency`).
- **Additive HTML Refinement (`Δ_html`):** Readability (`dom_smoothie`) + DOM boilerplate stripping + structure-to-body corroboration (`heading_body_corroborated`, `section_heading_aligned`, `heading_ridf_interaction`) that rejects clickbait titles and generic headings (`Overview`, `Conclusion`).
- **Histogram GBRT + Stratified Calibration:** Pure-Rust pre-binned `u8` Histogram GBRT with L1+L2 regularization, subsampling, validation early stopping, and stratified Platt / PAV Isotonic calibration per `(SourceType, has_html)`.

---

## Quickstart: Choose Either Mode

### Option A: Zero-Shot Mode (Offline, No Pretrained Weights)

Best for cold-start extraction, custom/non-standard prose, or maximum recall with zero external assets:

```rust
use yake_next::{Config, DocumentInput, Extractor, SourceType};

let mut extractor = Extractor::new(Config::default());

// Optional: ingest unlabeled background docs per (language, SourceType) for empirical IDF/RIDF
extractor.ingest_corpus_document(&DocumentInput::html(html_page, SourceType::Docs));

let result = extractor.extract(&DocumentInput::html(target_html, SourceType::Docs));
for kp in result.keyphrases {
    println!("{:.2}  {}", kp.score, kp.text);
}
```

### Option B: Pretrained Histogram GBRT + Empirical Multi-Domain Corpus

Best for calibrated `[0, 1]` probabilities, noise suppression, and benchmark-grade precision out of the box:

```rust
use yake_next::{Config, DocumentInput, Extractor, SourceType};

// Loads shipped models/en_gbrt.json (118 trees) + models/en_corpus_bg.json (3,669 multi-domain docs)
let extractor = Extractor::pretrained_en(Config::default())?;

let result = extractor.extract(&DocumentInput::plain_text(article, SourceType::News));
for kp in result.keyphrases {
    println!("p={:.2}  {}", kp.score, kp.text);
}
```

### Option B+: Pair with Real `Model2Vec` Semantic Embeddings (Recommended for Peak Accuracy)

Enable the `model2vec` feature in `Cargo.toml`:

```toml
yake-next = { version = "0.1", features = ["model2vec"] }
```

```rust
use std::sync::Arc;
use yake_next::{Config, DocumentInput, Extractor, Model2VecEmbedder, SourceType};

let embedder = Arc::new(Model2VecEmbedder::from_pretrained("minishlab/potion-base-8M")?);
let extractor = Extractor::pretrained_en(Config::default())?.with_embedder(embedder);

let result = extractor.extract(&DocumentInput::plain_text(article, SourceType::Academic));
for kp in result.keyphrases {
    println!("p={:.2}  {}", kp.score, kp.text);
}
```

*(Note: Set `config.min_score = 0.0` if you always want a fixed `top_k` list instead of calibrated abstention on low-confidence documents.)*

---

## Benchmarks, Tests & Reproducing Training

```bash
# Unit & head-to-head integration tests (13 tests)
cargo test

# Side-by-side comparison on YAKE's official demos + unseen public benchmark docs
cargo run --release --example yake_samples
cargo run --release --features model2vec --example yake_samples

# Structured HTML vs. plain-text + boilerplate & junk abstention ablations
cargo run --release --example benchmark

# Fetch real public corpora (Inspec, DUC-2001, SemEval-2017/2010, KPTimes, OpenKP)
# and retrain + benchmark Histogram GBRT from scratch
python3 scripts/fetch_corpora.py
cargo run --release --features model2vec --example train_gbrt
```

- See [WRITEUP.md](./WRITEUP.md) for the full engineering story, design decisions, failure modes we caught, and how to pick between modes.
- See [REPORT.md](./REPORT.md) for all 6 real public benchmark tables, feature importances, and the 10-bin calibration reliability table.
