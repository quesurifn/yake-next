use std::sync::OnceLock;

use english_pos_tagger::Tagger;

/// Universal Dependencies (UD) coarse part-of-speech tagset.
///
/// Using the 17-tag UD standard lets our NP chunker and feature extractor stay
/// decoupled from any specific language's tagger internals: today we ship a
/// high-accuracy pure-Rust English tagger (`english-pos-tagger`), and any
/// future multilingual UD tagger (e.g., ONNX mDeBERTa / UDPipe) plugs right in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PosTag {
    Noun,
    Propn,
    Adj,
    Verb,
    Adv,
    Adp,
    Det,
    Pron,
    Aux,
    Cconj,
    Sconj,
    Num,
    Part,
    Punct,
    Other,
}

impl PosTag {
    pub fn is_nominal(self) -> bool {
        matches!(self, PosTag::Noun | PosTag::Propn)
    }

    pub fn is_np_modifier(self) -> bool {
        matches!(self, PosTag::Adj | PosTag::Noun | PosTag::Propn)
    }
}

/// A single POS-tagged and lemmatized token within a sentence.
#[derive(Debug, Clone)]
pub struct TaggedToken {
    /// Clean original surface text (e.g., `"Kaggle"`, `"competitions"`, `"HTTP/3"`).
    pub surface: String,
    /// Lowercased lemmatized matching key (e.g., `"kaggle"`, `"competition"`, `"http/3"`).
    pub lemma: String,
    /// Universal Dependencies POS tag.
    pub pos: PosTag,
    /// True if this token is a technical identifier (`C++`, `HTTP/3`, `AVX-512`, `zero-copy`, `eBPF`).
    pub is_technical: bool,
    /// True if this token is an all-caps acronym (`CEO`, `RAG`, `CLI`, `SQL`, `XDP`).
    pub is_acronym: bool,
    /// True if this token starts with an uppercase letter (ignoring sentence-initial position).
    pub is_mid_sentence_cap: bool,
}

/// Pluggable POS tagger interface (returns UD-tagged & lemmatized tokens for a sentence).
pub trait PosTagger: Send + Sync {
    fn supports_language(&self, lang_code: &str) -> bool;
    fn tag_sentence(&self, sentence: &str) -> Vec<TaggedToken>;
}

/// Pure-Rust English POS tagger & lemmatizer powered by `english-pos-tagger`
/// (Brill transformation-based tagger with built-in 92k-word lexicon).
///
/// Augments raw Penn Treebank tagging with:
/// - Technical token preservation (`C++`, `HTTP/3`, `CVE-2026-1234`, `AVX-512`, `zero-copy`)
/// - Contextual nominalized `-ing` disambiguation (`machine learning`, `false sharing`,
///   `erasure coding`, `packet filtering` → `Noun`, while `is acquiring` / `hosting its` → `Verb`)
/// - Acronym & proper-noun recognition
pub struct EnglishPosTagger;

static SHARED_EN_TAGGER: OnceLock<Tagger> = OnceLock::new();

fn global_en_tagger() -> &'static Tagger {
    SHARED_EN_TAGGER.get_or_init(|| {
        let mut t = Tagger::new();
        // Seed common modern technical terms/acronyms that older Penn Treebank lexicons miss
        t.update_lexicon([
            ("api", vec!["NNP"]),
            ("cli", vec!["NNP"]),
            ("cpu", vec!["NNP"]),
            ("gpu", vec!["NNP"]),
            ("sram", vec!["NNP"]),
            ("hbm", vec!["NNP"]),
            ("simd", vec!["NNP"]),
            ("quic", vec!["NNP"]),
            ("ebpf", vec!["NNP"]),
            ("xdp", vec!["NNP"]),
            ("bpf", vec!["NNP"]),
            ("grpc", vec!["NNP"]),
            ("protobuf", vec!["NN"]),
            ("sql", vec!["NNP"]),
            ("sqlite", vec!["NNP"]),
            ("postgresql", vec!["NNP"]),
            ("kubernetes", vec!["NNP"]),
            ("docker", vec!["NNP"]),
            ("kafka", vec!["NNP"]),
            ("redis", vec!["NNP"]),
            ("prometheus", vec!["NNP"]),
            ("elasticsearch", vec!["NNP"]),
            ("webassembly", vec!["NNP"]),
            ("wasm", vec!["NNP"]),
            ("wasi", vec!["NNP"]),
            ("raft", vec!["NNP"]),
            ("rust", vec!["NNP"]),
            ("rustc", vec!["NNP"]),
            ("cargo", vec!["NNP"]),
            ("tokio", vec!["NNP"]),
            ("github", vec!["NNP"]),
            ("gitlab", vec!["NNP"]),
            ("gitter", vec!["NNP"]),
            ("kaggle", vec!["NNP"]),
            ("google", vec!["NNP"]),
            ("tensorflow", vec!["NNP"]),
            ("youtube", vec!["NNP"]),
            ("slack", vec!["NNP"]),
            ("startup", vec!["NN"]),
            ("startups", vec!["NNS"]),
            ("open-source", vec!["JJ"]),
            ("open", vec!["JJ", "VB"]),
            ("source", vec!["NN"]),
            ("dataset", vec!["NN"]),
            ("datasets", vec!["NNS"]),
            ("kernel", vec!["NN"]),
            ("kernels", vec!["NNS"]),
            ("mindshare", vec!["NN"]),
            ("cofounder", vec!["NN"]),
            ("cofounders", vec!["NNS"]),
            ("co-founder", vec!["NN"]),
            ("co-founders", vec!["NNS"]),
            ("microservices", vec!["NNS"]),
            ("serverless", vec!["JJ"]),
            ("quantization", vec!["NN"]),
            ("embeddings", vec!["NNS"]),
            ("embedding", vec!["NN"]),
            ("transformer", vec!["NN"]),
            ("transformers", vec!["NNS"]),
            ("llm", vec!["NNP"]),
            ("llms", vec!["NNPS"]),
            ("rag", vec!["NNP"]),
            ("lora", vec!["NNP"]),
            ("hnsw", vec!["NNP"]),
            ("bm25", vec!["NNP"]),
            ("mvcc", vec!["NNP"]),
            ("wal", vec!["NNP"]),
            ("nvme", vec!["NNP"]),
            ("tls", vec!["NNP"]),
            ("ddos", vec!["NNP"]),
            ("bgp", vec!["NNP"]),
            ("dnssec", vec!["NNP"]),
            ("istio", vec!["NNP"]),
            ("envoy", vec!["NNP"]),
            ("pgbouncer", vec!["NNP"]),
            ("fielddata", vec!["NN"]),
            ("autovacuum", vec!["NN"]),
            ("compaction", vec!["NN"]),
            ("memtables", vec!["NNS"]),
            ("sstables", vec!["NNS"]),
            ("sandboxing", vec!["NN"]),
            ("failover", vec!["NN"]),
            ("rebalancing", vec!["NN"]),
            ("sharding", vec!["NN"]),
            ("clippy", vec!["NNP"]),
            ("deadlock", vec!["NN"]),
            ("deadlocks", vec!["NNS"]),
            ("mutex", vec!["NN"]),
            ("mutexes", vec!["NNS"]),
            ("desalination", vec!["NN"]),
            ("lithography", vec!["NN"]),
            ("nanosheets", vec!["NNS"]),
            ("turbostat", vec!["NN"]),
            ("downclocking", vec!["NN"]),
            ("vectorization", vec!["NN"]),
            ("invalidation", vec!["NN"]),
            ("telemetry", vec!["NN"]),
            ("blocklists", vec!["NNS"]),
            ("unmodified", vec!["JJ"]),
            ("gooseneck", vec!["NN"]),
            ("ergonomic", vec!["JJ"]),
            ("hot-swappable", vec!["JJ"]),
            ("tactile", vec!["JJ"]),
            ("firmware", vec!["NN"]),
            ("planar", vec!["JJ"]),
            ("ldac", vec!["NNP"]),
            ("dac", vec!["NNP"]),
            ("anc", vec!["NNP"]),
        ]);
        t
    })
}

impl Default for EnglishPosTagger {
    fn default() -> Self {
        Self
    }
}

impl PosTagger for EnglishPosTagger {
    fn supports_language(&self, lang_code: &str) -> bool {
        matches!(lang_code, "eng" | "en" | "und")
    }

    fn tag_sentence(&self, sentence: &str) -> Vec<TaggedToken> {
        let tagger = global_en_tagger();

        // 1. Normalize Unicode curly quotes/apostrophes (`’`, `‘` -> `'`) so possessives
        //    like `GitLab’s Gitter` and `Sijbrandij’s blog` tokenize cleanly as `'s` (POS/Part)
        //    instead of stray `"s"` nouns!
        let normalized_quotes = sentence
            .replace('\u{2019}', "'")
            .replace('\u{2018}', "'")
            .replace('\u{201C}', "\"")
            .replace('\u{201D}', "\"");

        // 2. Normalize shouted ALL-CAPS pull-quotes (`'WE NEEDED TO SHIFT RESOURCES...'`)
        //    before POS tagging so Penn Treebank doesn't mislabel every shouted word as `NNP`.
        let alpha_total = normalized_quotes.chars().filter(|c| c.is_alphabetic()).count();
        let upper_total = normalized_quotes.chars().filter(|c| c.is_uppercase()).count();
        let clean_sentence = if alpha_total >= 16 && upper_total * 10 >= alpha_total * 8 {
            normalized_quotes.to_lowercase()
        } else {
            normalized_quotes
        };

        // 3. Pre-protect technical compounds containing `/`, `+`, `#`, `-`, or digits
        let mut protected: Vec<(String, String)> = Vec::new();
        let prepped = protect_technical_tokens(&clean_sentence, &mut protected);

        let raw_tokens = tagger.tag_sentence(&prepped);
        let mut out: Vec<TaggedToken> = Vec::with_capacity(raw_tokens.len());

        // Track raw Penn tags alongside UD tags for our contextual nominalized -ing pass
        let mut penn_tags: Vec<String> = Vec::with_capacity(raw_tokens.len());

        for (idx, tok) in raw_tokens.iter().enumerate() {
            let mut surface = tok.value.clone();
            let mut restored_tech = false;
            if let Some((_, orig)) = protected.iter().find(|(ph, _)| ph == &surface) {
                surface = orig.clone();
                restored_tech = true;
            }

            let penn = tok.pos.as_deref().unwrap_or("");
            let mut pos = if restored_tech {
                classify_protected_technical(&surface)
            } else {
                penn_to_ud(penn, &surface)
            };

            // Contraction/possessive tails (`'s`, `n't`, `'re`, `'ve`, `'ll`, `'m`, `'d`, stray `s`) are never nouns
            if surface.starts_with('\'')
                || surface.starts_with('’')
                || surface == "n't"
                || surface.eq_ignore_ascii_case("s")
            {
                pos = PosTag::Part;
            }

            let is_acro = is_acronym(&surface);
            let is_tech = restored_tech || is_technical_token(&surface);
            let is_mid_cap = idx > 0 && starts_with_upper(&surface);

            // Preserve all-caps acronyms (2+ uppercase letters) as Propn unless known non-noun
            if is_acro && !matches!(pos, PosTag::Det | PosTag::Pron | PosTag::Cconj | PosTag::Aux) {
                pos = PosTag::Propn;
            }

            // Technical hyphenated/alphanumeric tokens (e.g. `AVX-512`, `LSM-trees`, `CVE-2026-1234`,
            // `zero-copy`, `command-line`) should be nominal/adjectival rather than dropped.
            if is_tech && matches!(pos, PosTag::Other | PosTag::Verb) {
                pos = if surface.ends_with("ed") || surface.ends_with("able") || surface.ends_with("al") {
                    PosTag::Adj
                } else {
                    PosTag::Noun
                };
            }

            // Choose clean lemma: use tagger's lemma for common nouns/adjectives.
            // Also normalize Title-Case plural headings (e.g. `<h2>Memory Alignment Guarantees</h2>`
            // tagged NNP/NNPS by Title Case) so heading & body keys always match!
            let lemma = if is_tech {
                let lc = surface.to_lowercase();
                if penn == "NNPS" && lc.ends_with('s') && lc.len() > 3 {
                    lc[..lc.len() - 1].to_string()
                } else {
                    lc
                }
            } else if pos == PosTag::Propn {
                let lc = surface.to_lowercase();
                // If the word is Title-Case (not all-caps acronym) and ends in a regular plural `-s`,
                // query the tagger on the lowercased form to see if it's actually a plural common noun
                // (e.g., `Guarantees` -> `guarantee`, `Competitions` -> `competition`, `Strategies` -> `strategy`).
                if !is_acro && lc.len() > 4 && lc.ends_with('s') && !lc.ends_with("ss") {
                    let probe = tagger.tag_sentence(&lc);
                    if let Some(p) = probe.first() {
                        if matches!(p.pos.as_deref(), Some("NNS" | "NN")) {
                            p.lemma.as_deref().unwrap_or(&lc).to_lowercase()
                        } else {
                            lc
                        }
                    } else {
                        lc
                    }
                } else {
                    lc
                }
            } else {
                tok.lemma
                    .as_deref()
                    .unwrap_or(&surface)
                    .to_lowercase()
            };

            penn_tags.push(penn.to_string());
            out.push(TaggedToken {
                surface,
                lemma,
                pos,
                is_technical: is_tech,
                is_acronym: is_acro,
                is_mid_sentence_cap: is_mid_cap,
            });
        }

        // Contextual refinement pass:
        // 1. Nominalized `-ing` compounds (`machine learning`, `false sharing`, `erasure coding`,
        //    `packet filtering`, `write-ahead logging`, `deep learning`, `log compaction`):
        //    When a `VBG` (ending in `-ing`) is immediately preceded by `Noun`/`Propn`/`Adj`
        //    and NOT preceded by an auxiliary (`is`, `was`, `are`, `been`, `will`) AND NOT
        //    followed by a determiner/pronoun direct object (`hosting its`, `acquiring Kaggle`
        //    when preceded by `is`), treat it as a nominal head (`PosTag::Noun`)!
        for i in 0..out.len() {
            if penn_tags[i] == "VBG" && out[i].surface.to_lowercase().ends_with("ing") {
                let prev_pos = if i > 0 { Some(out[i - 1].pos) } else { None };
                let prev2_pos = if i > 1 { Some(out[i - 2].pos) } else { None };
                let next_pos = out.get(i + 1).map(|t| t.pos);

                let preceded_by_aux = matches!(prev_pos, Some(PosTag::Aux))
                    || matches!(prev2_pos, Some(PosTag::Aux))
                    || (i > 0 && is_be_verb(&out[i - 1].lemma));

                let followed_by_obj_det = matches!(next_pos, Some(PosTag::Det | PosTag::Pron));
                let preceded_by_np_mod = matches!(prev_pos, Some(PosTag::Noun | PosTag::Adj));
                let followed_by_noun = matches!(next_pos, Some(PosTag::Noun | PosTag::Propn));

                // Case A: `NOUN/ADJ + VBG` without auxiliary or pronoun object
                // e.g. `machine learning`, `erasure coding`, `false sharing`, `packet filtering`,
                // `data science and machine learning competitions`, `write-ahead logging`
                if !preceded_by_aux && !followed_by_obj_det && preceded_by_np_mod {
                    // Guard against transitive participle modifying an object after a noun subject
                    // like `"Google acquiring Kaggle"` (where prev is Propn and next is Propn)
                    if !(prev_pos == Some(PosTag::Propn) && next_pos == Some(PosTag::Propn)) {
                        out[i].pos = PosTag::Noun;
                        out[i].lemma = out[i].surface.to_lowercase();
                    }
                }
                // Case B: Gerund noun modifier directly before a head noun ONLY in a nominal
                // left-context (`DET` / `ADJ` / `NUM` / possessive `PRP$` / `'s` `Part`), e.g.
                // `a funding round`, `the operating system`, `new training data`, `its routing protocol`.
                // Rejects verbal clauses after prepositions/verbs/conjunctions/punctuation
                // (`about capturing knowledge`, `and distributing knowledge`, `chasing video views`,
                // `doing Q&As`) without relying on a hand-maintained verb blacklist.
                else if !preceded_by_aux && followed_by_noun {
                    let prev_penn = if i > 0 { penn_tags[i - 1].as_str() } else { "" };
                    let nominal_left_ctx = matches!(
                        prev_pos,
                        Some(PosTag::Det | PosTag::Adj | PosTag::Num | PosTag::Part)
                    ) || prev_penn == "PRP$";

                    if nominal_left_ctx && !is_light_verb_ing(&out[i].surface.to_lowercase()) {
                        out[i].pos = PosTag::Noun;
                        out[i].lemma = out[i].surface.to_lowercase();
                    }
                }
            }

            // 2. Sentence-initial unknown/capitalized proper nouns followed by a verb/aux
            //    (`Kaggle raised`, `GitLab acquires`, `FlashAttention fuses`) are Propn, not Verb!
            if i == 0
                && starts_with_upper(&out[i].surface)
                && matches!(out[i].pos, PosTag::Other)
            {
                out[i].pos = PosTag::Propn;
            }
        }

        out
    }
}

fn penn_to_ud(penn: &str, surface: &str) -> PosTag {
    if surface.chars().all(|c| !c.is_alphanumeric()) {
        return PosTag::Punct;
    }
    match penn {
        "NN" | "NNS" => PosTag::Noun,
        "NNP" | "NNPS" => PosTag::Propn,
        "JJ" | "JJR" | "JJS" => PosTag::Adj,
        "MD" => PosTag::Aux,
        "VB" | "VBD" | "VBG" | "VBN" | "VBP" | "VBZ" => {
            if is_be_verb(&surface.to_lowercase()) {
                PosTag::Aux
            } else {
                PosTag::Verb
            }
        }
        "RB" | "RBR" | "RBS" | "WRB" => PosTag::Adv,
        "IN" | "TO" => PosTag::Adp,
        "DT" | "PDT" | "WDT" => PosTag::Det,
        "PRP" | "PRP$" | "WP" | "WP$" | "EX" => PosTag::Pron,
        "CC" => PosTag::Cconj,
        "CD" => PosTag::Num,
        "POS" | "RP" => PosTag::Part,
        _ => PosTag::Other,
    }
}

fn is_be_verb(lc: &str) -> bool {
    matches!(
        lc,
        "is" | "are" | "was" | "were" | "be" | "been" | "being" | "am" | "has" | "have" | "had"
    )
}

/// Minimal grammatical light-verb exclusion for `DET + VBG + NOUN` edge cases.
fn is_light_verb_ing(lc: &str) -> bool {
    matches!(lc, "doing" | "having" | "being" | "getting" | "making")
}

/// Replace technical tokens containing `/`, `+`, `#`, `&`, `-`, or digits (like
/// `HTTP/3`, `C++`, `CVE-2026-1234`, `zero-copy`, `Reed-Solomon`, `AVX-512`, `command-line`)
/// with pure-alphabetic placeholders (`XTECHAAA`, `XTECHAAB`, ...) so `english-pos-tagger`
/// never splits them on hyphens, slashes, or digit boundaries.
fn protect_technical_tokens(text: &str, map: &mut Vec<(String, String)>) -> String {
    let mut out = String::with_capacity(text.len() + 32);
    for (i, chunk) in text.split_whitespace().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let start = chunk
            .find(|c: char| c.is_alphanumeric())
            .unwrap_or(chunk.len());
        let rest = &chunk[start..];
        let end = rest
            .rfind(|c: char| c.is_alphanumeric() || matches!(c, '+' | '#'))
            .map(|idx| idx + rest[idx..].chars().next().map(char::len_utf8).unwrap_or(0))
            .unwrap_or(0);
        let leading = &chunk[..start];
        let core = &rest[..end];
        let trailing = &rest[end..];

        let has_alpha = core.chars().any(|c| c.is_alphabetic());
        let has_special = core.chars().any(|c| matches!(c, '/' | '+' | '#' | '&' | '-'));
        let has_digit = core.chars().any(|c| c.is_ascii_digit());

        let needs_protect = !core.is_empty()
            && !core.contains("://")
            && core.len() <= 32
            && has_alpha
            && (has_special || has_digit)
            && core.matches('/').count() <= 2
            && core.matches('-').count() <= 3;

        if needs_protect {
            let ph = alphabetic_placeholder(map.len());
            map.push((ph.clone(), core.to_string()));
            out.push_str(leading);
            out.push_str(&ph);
            out.push_str(trailing);
        } else {
            out.push_str(chunk);
        }
    }
    out
}

/// Pure ASCII-letter placeholder (`XTECHAAA` .. `XTECHZZZ`) that Penn Treebank tokenizers
/// always keep as a single intact token.
fn alphabetic_placeholder(idx: usize) -> String {
    let a = b'A' + ((idx / 676) % 26) as u8;
    let b = b'A' + ((idx / 26) % 26) as u8;
    let c = b'A' + (idx % 26) as u8;
    format!("XTECH{}{}{}", a as char, b as char, c as char)
}

fn classify_protected_technical(surface: &str) -> PosTag {
    let lc = surface.to_lowercase();
    if lc.contains('/') || lc.contains('+') || lc.contains('#') || lc.chars().any(|c| c.is_ascii_digit()) {
        return PosTag::Propn;
    }
    // Hyphenated adjectival compounds (`zero-copy`, `open-source`, `hot-swappable`, `low-rank`, `read-heavy`)
    if lc.ends_with("ed")
        || lc.ends_with("able")
        || lc.ends_with("ible")
        || lc.ends_with("heavy")
        || lc.ends_with("free")
        || lc.ends_with("scale")
        || lc.starts_with("zero-")
        || lc.starts_with("open-")
        || lc.starts_with("low-")
        || lc.starts_with("high-")
        || lc.starts_with("multi-")
        || lc.starts_with("sub-")
    {
        return PosTag::Adj;
    }
    if surface.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
        PosTag::Propn
    } else {
        PosTag::Noun
    }
}

fn is_acronym(s: &str) -> bool {
    let alpha = s.chars().filter(|c| c.is_alphabetic()).count();
    // Real acronyms are typically 2..=6 uppercase letters (CEO, RAG, SQL, HTTP, WASI, GDPR);
    // longer ALL-CAPS tokens (`CAPTURING`, `DISTRIBUTING`, `KNOWLEDGE`) are shouted pull-quotes!
    (2..=6).contains(&alpha) && s.chars().all(|c| !c.is_alphabetic() || c.is_uppercase())
}

fn starts_with_upper(s: &str) -> bool {
    s.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
}

fn is_technical_token(s: &str) -> bool {
    let has_alpha = s.chars().any(|c| c.is_alphabetic());
    let has_digit = s.chars().any(|c| c.is_ascii_digit());
    let has_sym = s.chars().any(|c| matches!(c, '+' | '#' | '/' | '_'));
    // True technical casing starts lowercase then jumps uppercase (`eBPF`, `gRPC`, `iOS`, `macOS`, `x86_64`),
    // avoiding double-counting ordinary PascalCase brand names (`TopCoder`, `GitHub`) that are already `Propn`.
    let starts_lower_then_upper = s.chars().next().map(|c| c.is_lowercase()).unwrap_or(false)
        && s.chars().skip(1).any(|c| c.is_uppercase());
    let is_hyphenated_tech = s.contains('-')
        && (has_digit
            || s.to_lowercase().starts_with("zero-")
            || s.to_lowercase().starts_with("write-")
            || s.to_lowercase().starts_with("command-")
            || s.to_lowercase().starts_with("lock-")
            || s.to_lowercase().starts_with("high-")
            || s.to_lowercase().starts_with("low-")
            || s.to_lowercase().starts_with("multi-"));
    has_alpha && (has_digit || has_sym || starts_lower_then_upper || is_hyphenated_tech)
}
