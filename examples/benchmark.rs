use std::time::Instant;

use yake_next::{
    evaluate_extractor, parse_document, score_single_doc, strip_html_naive, CalibrationMethod,
    Config, DocumentInput, EvalSummary, Extractor, LabeledDocument, ModelKind, SourceType, Trainer,
    TrainingConfig,
};

fn wrap_html(
    title: &str,
    meta_desc: &str,
    h1: &str,
    sections: &[(&str, &str)],
    site_name: &str,
    source: SourceType,
) -> String {
    let nav = match source {
        SourceType::Docs => {
            "<nav class='navbar'><a href='/'>Docs Home</a> <a href='/api'>API Reference</a> <a href='/guides'>Guides</a> <a href='/changelog'>Changelog</a> <a href='/login'>Sign In</a></nav>"
        }
        SourceType::News => {
            "<nav class='navigation'><a href='/'>Top Stories</a> <a href='/world'>World</a> <a href='/tech'>Technology</a> <a href='/markets'>Markets</a> <a href='/subscribe'>Subscribe Now</a></nav>"
        }
        SourceType::Product => {
            "<nav class='navbar'><a href='/'>Shop All</a> <a href='/deals'>Today Deals</a> <a href='/cart'>Add to Cart</a> <a href='/orders'>Free Shipping</a> <a href='/account'>Account</a></nav>"
        }
        SourceType::Forum => {
            "<nav class='navbar'><a href='/'>Latest Topics</a> <a href='/categories'>Categories</a> <a href='/reply'>New Post</a> <a href='/login'>Log In</a></nav>"
        }
        _ => {
            "<nav class='navbar'><a href='/'>Home</a> <a href='/blog'>Articles</a> <a href='/about'>About</a> <a href='/newsletter'>Subscribe</a></nav>"
        }
    };

    let mut body_sections = String::new();
    for (heading, para) in sections {
        if !heading.is_empty() {
            body_sections.push_str(&format!("<h2>{heading}</h2>\n"));
        }
        body_sections.push_str(&format!("<p>{para}</p>\n"));
    }

    format!(
        r#"<!DOCTYPE html>
<html>
<head>
  <title>{title} | {site_name}</title>
  <meta name="description" content="{meta_desc}">
</head>
<body>
  {nav}
  <div id="cookie-banner" class="cookie-consent">We use cookies and tracking pixels to personalize content and ads. Click Accept All Cookies to continue browsing {site_name}.</div>
  <main>
    <article>
      <h1>{h1}</h1>
      {body_sections}
    </article>
  </main>
  <aside class="sidebar">
    <h3>Related Posts</h3>
    <ul>
      <li>Sign up for our weekly newsletter</li>
      <li>Top 10 trending articles this week</li>
      <li>Follow us on social media for daily updates</li>
    </ul>
  </aside>
  <footer>Copyright 2026 {site_name}. All rights reserved. Privacy Policy. Terms of Service. Contact Support.</footer>
</body>
</html>"#
    )
}

fn eval_yake_baseline(docs: &[LabeledDocument], clean_html_first: bool) -> EvalSummary {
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

    let cfg = yake_rust::Config {
        ngrams: 3,
        ..yake_rust::Config::default()
    };

    let start = Instant::now();
    for doc in docs {
        let text = if doc.is_html {
            if clean_html_first {
                let parsed = parse_document(&doc.content, true, None);
                if parsed.title_text.is_empty() {
                    parsed.body_text
                } else {
                    format!("{}.\n{}", parsed.title_text, parsed.body_text)
                }
            } else {
                strip_html_naive(&doc.content)
            }
        } else {
            doc.content.clone()
        };

        // Pick predefined YAKE stopwords when available for the language hint
        let sw_code = match doc.language_hint.as_deref() {
            Some("deu") => Some("de"),
            Some("spa") => Some("es"),
            Some("fra") => Some("fr"),
            Some("rus") => Some("ru"),
            Some("ara") => Some("ar"),
            Some("jpn") => Some("ja"),
            Some("cmn") => Some("zh"),
            Some("eng") | None => Some("en"),
            _ => None,
        };
        let stopwords = sw_code
            .and_then(yake_rust::StopWords::predefined)
            .unwrap_or_else(|| yake_rust::StopWords::custom(std::collections::HashSet::new()));

        let items = yake_rust::get_n_best(10, &text, &stopwords, &cfg);
        if doc.gold_keyphrases.is_empty() {
            junk_docs += 1;
            if items.is_empty() {
                junk_abstained += 1;
            }
        } else {
            content_docs += 1;
            // YAKE scores are inverted (lower is better), unnormalized, non-probabilistic
            let preds: Vec<(String, Vec<String>, f64)> = items
                .into_iter()
                .map(|it| (it.raw, Vec::new(), it.score))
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

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let c = content_docs.max(1) as f64;
    let j = junk_docs.max(1) as f64;
    let total = (content_docs + junk_docs).max(1) as f64;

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
        mean_content_top1_score: 0.0,
        mean_junk_top1_score: 0.0,
        ece: f64::NAN,
        brier: f64::NAN,
        log_loss: f64::NAN,
        avg_latency_ms: elapsed_ms / total,
    }
}

fn english_train_docs() -> Vec<LabeledDocument> {
    vec![
        LabeledDocument {
            content: wrap_html(
                "Raft Consensus Algorithm Guide",
                "Understand leader election, log replication, and safety in Raft.",
                "Raft Consensus Algorithm",
                &[
                    ("Overview", "Documentation guide. Click install to start. The <strong>Raft consensus</strong> protocol coordinates replicated state machines across distributed nodes. Raft consensus separates leader election from log replication."),
                    ("Leader Election", "When followers stop receiving heartbeats, a candidate requests votes using randomized election timeouts to prevent split votes during leader election."),
                    ("Log Replication", "The leader appends client commands to its log and replicates entries via AppendEntries RPCs until a quorum commits log replication."),
                ],
                "SysDocs",
                SourceType::Docs,
            ),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "raft consensus".into(),
                "leader election".into(),
                "log replication".into(),
                "replicated state machines".into(),
                "election timeouts".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "PostgreSQL Autovacuum Tuning",
                "Prevent table bloat and transaction ID wraparound in PostgreSQL.",
                "PostgreSQL Autovacuum Tuning",
                &[
                    ("Overview", "Documentation guide. Click install to configure parameters. Heavy update workloads create dead tuples that cause severe <strong>table bloat</strong> unless PostgreSQL autovacuum reclaims space."),
                    ("Transaction ID Wraparound", "Freeze thresholds prevent transaction ID wraparound by marking old tuple headers frozen before the 32-bit counter wraps."),
                    ("Conclusion", "Tune autovacuum cost limits and scale factors to keep table bloat predictable."),
                ],
                "SysDocs",
                SourceType::Docs,
            ),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "postgresql autovacuum".into(),
                "table bloat".into(),
                "transaction id wraparound".into(),
                "dead tuples".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "Kubernetes Ingress TLS Configuration",
                "Automate TLS certificates with cert-manager and Kubernetes Ingress.",
                "Kubernetes Ingress TLS Configuration",
                &[
                    ("Prerequisites", "Documentation guide. Click install before configuring routing. A <strong>Kubernetes Ingress</strong> controller terminates HTTPS traffic and routes requests to backend services."),
                    ("Certificate Automation", "Deploy <code>cert-manager</code> with ACME issuers to renew TLS certificates automatically without manual secret rotation."),
                ],
                "SysDocs",
                SourceType::Docs,
            ),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "kubernetes ingress".into(),
                "tls certificates".into(),
                "cert-manager".into(),
                "acme issuers".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "Kafka Consumer Group Rebalancing",
                "Minimize latency spikes with cooperative sticky partition assignment.",
                "Kafka Consumer Group Rebalancing",
                &[
                    ("Overview", "Documentation guide. Click install to inspect brokers. Eager rebalancing pauses all partition consumption during a <strong>consumer group</strong> membership change."),
                    ("Cooperative Sticky Assignor", "The cooperative sticky assignor migrates only revoked Kafka partitions incrementally, avoiding stop-the-world pauses."),
                ],
                "SysDocs",
                SourceType::Docs,
            ),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "consumer group".into(),
                "kafka partitions".into(),
                "cooperative sticky assignor".into(),
                "eager rebalancing".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "Central Bank Holds Interest Rates Amid Core Inflation Cooling",
                "Monetary policy committee signals patience as core inflation eases.",
                "Central Bank Holds Interest Rates Amid Core Inflation Cooling",
                &[
                    ("", "Policymakers voted unanimously to hold benchmark <strong>interest rates</strong> steady after quarterly data showed core inflation cooling toward the two percent target."),
                    ("Bond Market Reaction", "Treasury yields declined across two-year maturities as traders priced in gradual rate cuts later this year while labor market hiring remained resilient."),
                ],
                "Daily Ledger",
                SourceType::News,
            ),
            is_html: true,
            source_type: SourceType::News,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "interest rates".into(),
                "core inflation".into(),
                "treasury yields".into(),
                "rate cuts".into(),
                "labor market".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "Grid-Scale Sodium-Ion Batteries Enter Commercial Utility Deployment",
                "Utilities deploy sodium-ion storage to cut grid curtailment costs.",
                "Grid-Scale Sodium-Ion Batteries Enter Commercial Utility Deployment",
                &[
                    ("", "Regional power utilities commissioned their first grid-scale <strong>sodium-ion batteries</strong>, offering lower raw material costs and safer thermal stability than lithium iron phosphate packs."),
                    ("Renewable Integration", "Battery energy storage systems absorb midday solar curtailment and discharge during evening peak demand without relying on scarce cobalt supply chains."),
                ],
                "Daily Ledger",
                SourceType::News,
            ),
            is_html: true,
            source_type: SourceType::News,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "sodium-ion batteries".into(),
                "thermal stability".into(),
                "battery energy storage".into(),
                "solar curtailment".into(),
                "peak demand".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "You Won't Believe This One Crazy Trick That Changed Everything",
                "Practical lessons migrating a monolithic queue to SQLite WAL mode.",
                "You Won't Believe This One Crazy Trick That Changed Everything",
                &[
                    ("Introduction", "After years fighting broker outages, we replaced our distributed job broker with <strong>SQLite WAL</strong> mode on local NVMe storage."),
                    ("Write-Ahead Logging", "Write-ahead logging allows concurrent readers alongside a single writer, delivering sub-millisecond job dequeue latency with simple Litestream backups."),
                ],
                "DevDiary",
                SourceType::Blog,
            ),
            is_html: true,
            source_type: SourceType::Blog,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "sqlite wal".into(),
                "write-ahead logging".into(),
                "nvme storage".into(),
                "litestream backups".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "Titanium Pour-Over Coffee Kettle with PID Temperature Control",
                "Precision gooseneck kettle with variable PID brewing control.",
                "Titanium Pour-Over Coffee Kettle",
                &[
                    ("Overview", "Free shipping and customer reviews. Add to cart today. This <strong>gooseneck kettle</strong> uses PID temperature control to hold water within one degree for pour-over coffee extraction."),
                    ("Specifications", "Features a counterbalanced handle, matte titanium body, and rapid 1200W heating base."),
                ],
                "GearMart",
                SourceType::Product,
            ),
            is_html: true,
            source_type: SourceType::Product,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "gooseneck kettle".into(),
                "pid temperature control".into(),
                "pour-over coffee".into(),
                "titanium".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "Mechanical Split Ergonomic Keyboard with Hot-Swappable Switches",
                "Programmable split keyboard with QMK firmware and tactile switches.",
                "Split Ergonomic Keyboard",
                &[
                    ("Overview", "Free shipping and customer reviews. Add to cart now. Designed for all-day typing comfort, this <strong>split ergonomic keyboard</strong> features tenting legs and hot-swappable tactile switches."),
                    ("Firmware", "Customize keymaps and macros with open-source <code>QMK firmware</code> over USB-C."),
                ],
                "GearMart",
                SourceType::Product,
            ),
            is_html: true,
            source_type: SourceType::Product,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "split ergonomic keyboard".into(),
                "tactile switches".into(),
                "qmk firmware".into(),
                "hot-swappable".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "Thread: Fixing Tokio Async Mutex Deadlocks Across Await Points",
                "Forum discussion on avoiding deadlocks with Tokio async mutexes.",
                "Fixing Tokio Async Mutex Deadlocks",
                &[
                    ("", "Posted by dev_alex. Reply or quote this post. Holding a standard <code>std::sync::Mutex</code> guard across an await point caused worker starvation and <strong>async mutex deadlocks</strong> in our Tokio runtime."),
                    ("", "Reply by rust_guru: Drop the lock guard before awaiting, or switch to message passing with bounded <code>mpsc</code> channels instead of shared mutexes."),
                ],
                "RustForum",
                SourceType::Forum,
            ),
            is_html: true,
            source_type: SourceType::Forum,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "async mutex deadlocks".into(),
                "tokio runtime".into(),
                "worker starvation".into(),
                "mpsc channels".into(),
            ],
        },
        // Unstructured plain text training docs (Academic, Long multi-section, Chat/Tickets)
        LabeledDocument {
            content: "FlashAttention accelerates Transformer self-attention by tiling query, key, and value blocks inside fast on-chip GPU SRAM. By avoiding materializing the quadratic attention matrix in high-bandwidth memory (HBM), FlashAttention cuts memory reads and achieves exact attention outputs at higher throughput.".into(),
            is_html: false,
            source_type: SourceType::Academic,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "flashattention".into(),
                "transformer self-attention".into(),
                "gpu sram".into(),
                "high-bandwidth memory".into(),
                "attention matrix".into(),
            ],
        },
        LabeledDocument {
            content: "Low-Rank Adaptation (LoRA) freezes pretrained transformer weights and injects trainable rank-decomposition matrices into each attention projection layer. LoRA dramatically shrinks optimizer memory requirements during fine-tuning while adding zero inference latency once merged into base weights.".into(),
            is_html: false,
            source_type: SourceType::Academic,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "low-rank adaptation".into(),
                "rank-decomposition matrices".into(),
                "optimizer memory".into(),
                "inference latency".into(),
            ],
        },
        LabeledDocument {
            content: "Speculative decoding speeds up autoregressive language model inference by pairing a lightweight draft model with a larger target verifier. The target model validates multiple draft tokens in a single parallel forward pass, preserving the exact target sampling distribution via rejection sampling.".into(),
            is_html: false,
            source_type: SourceType::Academic,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "speculative decoding".into(),
                "draft model".into(),
                "rejection sampling".into(),
                "parallel forward pass".into(),
            ],
        },
        LabeledDocument {
            content: "Yesterday our on-call team reviewed routine deployment metrics and checked dashboard alerts across staging clusters.\n\nEverything appeared stable until midnight traffic ramped up across the European edge PoPs.\n\nRoot cause analysis traced the outage to BGP route flapping and DNSSEC validation failures at the upstream transit provider. Automated BGP route flapping mitigation and secondary DNSSEC resolvers restored connectivity within twelve minutes.".into(),
            is_html: false,
            source_type: SourceType::Chat,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "bgp route flapping".into(),
                "dnssec validation failures".into(),
                "transit provider".into(),
            ],
        },
        LabeledDocument {
            content: "hey team production checkout api throwing 502s after redis sentinel failover, connection pool exhausted on stripe webhook workers, restarting pgbouncer cleared stale tcp sockets".into(),
            is_html: false,
            source_type: SourceType::Chat,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "redis sentinel failover".into(),
                "connection pool".into(),
                "stripe webhook workers".into(),
                "pgbouncer".into(),
            ],
        },
        // Junk / Abstention training docs
        LabeledDocument {
            content: "<html><head><title>404 Not Found</title></head><body><nav>Home Pricing Login</nav><main><h1>404 Page Not Found</h1><p>Sorry, the page you requested could not be found. Return to homepage.</p></main><footer>Copyright 2026 Privacy Policy</footer></body></html>".into(),
            is_html: true,
            source_type: SourceType::Generic,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![],
        },
        LabeledDocument {
            content: "<html><head><title>Sign In</title></head><body><div class='cookie-consent'>Please enable cookies and log in with your email and password to view this page.</div></body></html>".into(),
            is_html: true,
            source_type: SourceType::Generic,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![],
        },
        LabeledDocument {
            content: "Thanks! Looks good to me, let's ship it tomorrow.".into(),
            is_html: false,
            source_type: SourceType::Chat,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![],
        },
    ]
}

fn english_cal_docs() -> Vec<LabeledDocument> {
    vec![
        LabeledDocument {
            content: wrap_html(
                "Prometheus Histogram Quantiles and Cardinality Limits",
                "Avoid high-cardinality label explosions in Prometheus metrics.",
                "Prometheus Histogram Quantiles",
                &[
                    ("Overview", "Documentation guide. Click install to scrape endpoints. Unbounded user IDs in metric labels trigger <strong>cardinality explosions</strong> that exhaust Prometheus memory."),
                    ("Native Histograms", "Native histograms track latency quantiles efficiently without pre-defining rigid bucket boundaries."),
                ],
                "SysDocs",
                SourceType::Docs,
            ),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "cardinality explosions".into(),
                "native histograms".into(),
                "latency quantiles".into(),
                "prometheus".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "Why Everyone Is Wrong About Modern Software Architecture",
                "Real bottlenecks in gRPC protobuf serialization and HTTP/2 multiplexing.",
                "Why Everyone Is Wrong About Modern Software Architecture",
                &[
                    ("Introduction", "Before rewriting microservices, profile your wire overhead. <strong>gRPC protobuf</strong> encoding and HTTP/2 flow-control windows often dominate tail latency."),
                    ("Head-of-Line Blocking", "TCP packet loss induces head-of-line blocking across multiplexed streams, motivating migrations toward HTTP/3 over QUIC."),
                ],
                "DevDiary",
                SourceType::Blog,
            ),
            is_html: true,
            source_type: SourceType::Blog,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "grpc protobuf".into(),
                "head-of-line blocking".into(),
                "http/3".into(),
                "quic".into(),
                "tail latency".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "Semiconductor Foundries Expand High-NA EUV Lithography Capacity",
                "Chipmakers install High-NA EUV scanners for sub-2nm logic nodes.",
                "Semiconductor Foundries Expand High-NA EUV Lithography Capacity",
                &[
                    ("", "Leading chip foundries began installing <strong>High-NA EUV</strong> lithography scanners to pattern sub-2nm transistor gates with fewer multi-patterning masks."),
                    ("Yield Ramp", "Backside power delivery networks and gate-all-around nanosheets are expected to enter volume wafer production next year."),
                ],
                "Daily Ledger",
                SourceType::News,
            ),
            is_html: true,
            source_type: SourceType::News,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "high-na euv".into(),
                "lithography scanners".into(),
                "backside power delivery".into(),
                "gate-all-around nanosheets".into(),
            ],
        },
        LabeledDocument {
            content: "Retrieval-Augmented Generation (RAG) grounds language models by fetching dense vector passages via approximate nearest neighbor indexes such as HNSW. Hybrid search combining BM25 lexical matching with dense embeddings improves recall on rare entity identifiers.".into(),
            is_html: false,
            source_type: SourceType::Academic,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "retrieval-augmented generation".into(),
                "approximate nearest neighbor".into(),
                "hnsw".into(),
                "hybrid search".into(),
                "bm25".into(),
            ],
        },
        LabeledDocument {
            content: "prod alert: envoy sidecar memory leak after upgrading istio mesh, grpc keepalive timeouts spiking across payment pods, rolling back to v1.23 fixed memory growth".into(),
            is_html: false,
            source_type: SourceType::Chat,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "envoy sidecar".into(),
                "memory leak".into(),
                "istio mesh".into(),
                "grpc keepalive timeouts".into(),
            ],
        },
        LabeledDocument {
            content: "<html><head><title>Access Denied</title></head><body><nav>Home Login</nav><p>403 Forbidden. You do not have permission to view this resource.</p><footer>Terms of Service</footer></body></html>".into(),
            is_html: true,
            source_type: SourceType::Generic,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![],
        },
        LabeledDocument {
            content: "ok sounds good, see you at standup!".into(),
            is_html: false,
            source_type: SourceType::Chat,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![],
        },
    ]
}

fn english_test_html_docs() -> Vec<LabeledDocument> {
    vec![
        LabeledDocument {
            content: wrap_html(
                "eBPF Packet Filtering with XDP in Linux Kernels",
                "Drop DDoS traffic at line rate using eBPF and XDP hooks.",
                "eBPF Packet Filtering with XDP",
                &[
                    ("Overview", "Documentation guide. Click install to compile probes. Express Data Path (XDP) executes verified <strong>eBPF programs</strong> directly inside the network driver before socket buffer allocation."),
                    ("DDoS Mitigation", "Line-rate packet filtering drops malformed SYN floods in nanoseconds, allowing XDP firewalls to saturate 100GbE interfaces without kernel overhead."),
                    ("Conclusion", "Combining XDP with BPF maps enables lock-free telemetry and dynamic blocklists."),
                ],
                "SysDocs",
                SourceType::Docs,
            ),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "ebpf programs".into(),
                "express data path".into(),
                "packet filtering".into(),
                "syn floods".into(),
                "bpf maps".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "LSM-Tree Compaction Strategies in RocksDB",
                "Balance write amplification and read latency with leveled compaction.",
                "LSM-Tree Compaction Strategies",
                &[
                    ("Prerequisites", "Documentation guide. Click install before tuning RocksDB. Log-Structured Merge-Trees (LSM-trees) buffer random writes in memtables before flushing immutable SSTables to disk."),
                    ("Leveled Compaction", "Leveled compaction merges overlapping SSTables to cap space amplification, while Bloom filters skip unnecessary disk seeks during point lookups."),
                ],
                "SysDocs",
                SourceType::Docs,
            ),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "lsm-trees".into(),
                "leveled compaction".into(),
                "sstables".into(),
                "bloom filters".into(),
                "write amplification".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "WebAssembly Sandboxing with WASI Preview 2",
                "Run untrusted plugins safely using WASI capability-based security.",
                "WebAssembly Sandboxing with WASI",
                &[
                    ("Overview", "Documentation guide. Click install to run Wasmtime. <strong>WebAssembly sandboxing</strong> isolates multi-tenant plugins with deterministic memory limits and sub-millisecond cold starts."),
                    ("Capability Security", "Under WASI Preview 2, guest modules access filesystems or sockets only through explicit capability handles defined in WIT interfaces."),
                ],
                "SysDocs",
                SourceType::Docs,
            ),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "webassembly sandboxing".into(),
                "wasi preview 2".into(),
                "capability handles".into(),
                "wit interfaces".into(),
                "cold starts".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "This Surprising Mistake Almost Destroyed Our Entire Startup",
                "How CPU cache false sharing cut multi-threaded Rust throughput by 6x.",
                "This Surprising Mistake Almost Destroyed Our Entire Startup",
                &[
                    ("Introduction", "Our lock-free metrics counter slowed down as we added cores. Hardware perf counters immediately pointed to <strong>false sharing</strong> across 64-byte CPU cache lines."),
                    ("Cache Line Alignment", "Adding <code>#[repr(align(64))]</code> padding separated per-thread atomic counters onto distinct cache lines, eliminating MESI cache invalidation storms and restoring linear scaling."),
                ],
                "DevDiary",
                SourceType::Blog,
            ),
            is_html: true,
            source_type: SourceType::Blog,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "false sharing".into(),
                "cpu cache lines".into(),
                "atomic counters".into(),
                "cache invalidation".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "Ocean Desalination Plants Adopt Reverse Osmosis Energy Recovery",
                "Isobaric pressure exchangers slash electricity costs at coastal plants.",
                "Ocean Desalination Plants Adopt Reverse Osmosis Energy Recovery",
                &[
                    ("", "Municipal water agencies upgraded coastal <strong>desalination plants</strong> with isobaric pressure exchangers that recycle hydraulic pressure from high-salinity brine streams."),
                    ("Grid Decarbonization", "High-efficiency reverse osmosis membranes cut specific energy consumption below three kilowatt-hours per cubic meter while brine diffusers protect marine ecosystems."),
                ],
                "Daily Ledger",
                SourceType::News,
            ),
            is_html: true,
            source_type: SourceType::News,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "desalination plants".into(),
                "reverse osmosis".into(),
                "isobaric pressure exchangers".into(),
                "brine streams".into(),
                "energy consumption".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "Low-Earth Orbit Satellite Direct-to-Cell Connectivity Clears Tests",
                "Phased-array antennas enable standard LTE phones to text via satellites.",
                "Low-Earth Orbit Satellite Direct-to-Cell Connectivity Clears Tests",
                &[
                    ("", "Telecom carriers completed orbital voice and messaging trials for <strong>direct-to-cell connectivity</strong> using unmodified LTE smartphones in remote dead zones."),
                    ("Doppler Compensation", "Onboard phased-array antennas dynamically correct Doppler frequency shifts as low-Earth orbit satellites cross the horizon at seven kilometers per second."),
                ],
                "Daily Ledger",
                SourceType::News,
            ),
            is_html: true,
            source_type: SourceType::News,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "direct-to-cell connectivity".into(),
                "phased-array antennas".into(),
                "doppler frequency shifts".into(),
                "low-earth orbit satellites".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "Ultrasonic Noise-Canceling Studio Monitor Headphones",
                "Planar magnetic studio headphones with hybrid ANC and LDAC.",
                "Planar Magnetic Studio Headphones",
                &[
                    ("Overview", "Free shipping and customer reviews. Add to cart today. Engineered for mastering engineers, these <strong>planar magnetic</strong> studio headphones deliver flat frequency response and low harmonic distortion."),
                    ("Connectivity", "Supports lossless USB-C DAC playback alongside Bluetooth <code>LDAC</code> wireless monitoring."),
                ],
                "GearMart",
                SourceType::Product,
            ),
            is_html: true,
            source_type: SourceType::Product,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "planar magnetic".into(),
                "studio headphones".into(),
                "harmonic distortion".into(),
                "frequency response".into(),
                "ldac".into(),
            ],
        },
        LabeledDocument {
            content: wrap_html(
                "Thread: Debugging SIMD AVX-512 Register Downclocking on Linux",
                "Why heavy AVX-512 loops lowered CPU turbo frequency.",
                "Debugging SIMD AVX-512 Downclocking",
                &[
                    ("", "Posted by perf_eng. Reply or quote this post. Vectorizing our dot-product kernel with <strong>AVX-512 instructions</strong> triggered frequency downclocking on older Xeon cores, hurting overall SIMD throughput."),
                    ("", "Reply by simd_dev: Benchmark 256-bit AVX2 vectorization alongside AVX-512 and inspect core turbo ratios with turbostat."),
                ],
                "RustForum",
                SourceType::Forum,
            ),
            is_html: true,
            source_type: SourceType::Forum,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "avx-512 instructions".into(),
                "frequency downclocking".into(),
                "avx2 vectorization".into(),
                "simd".into(),
            ],
        },
    ]
}

fn english_test_plain_docs() -> Vec<LabeledDocument> {
    vec![
        LabeledDocument {
            content: "Product Quantization (PQ) compresses high-dimensional dense vectors by partitioning each vector into disjoint subspaces and quantizing each subvector to its nearest k-means centroid. Asymmetric distance computation evaluates inner products directly via precomputed lookup tables, enabling billion-scale vector search in RAM.".into(),
            is_html: false,
            source_type: SourceType::Academic,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "product quantization".into(),
                "dense vectors".into(),
                "k-means centroid".into(),
                "asymmetric distance computation".into(),
                "vector search".into(),
            ],
        },
        LabeledDocument {
            content: "Multi-Version Concurrency Control (MVCC) enables snapshot isolation in relational databases so read transactions never block concurrent writers. Each row update appends a versioned tuple stamped with transaction identifiers, while garbage collection purges obsolete versions once active snapshots advance.".into(),
            is_html: false,
            source_type: SourceType::Academic,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "multi-version concurrency control".into(),
                "snapshot isolation".into(),
                "versioned tuple".into(),
                "garbage collection".into(),
            ],
        },
        // Long multi-section unstructured document where core technical topics appear LATE (tests YAKE positional decay!)
        LabeledDocument {
            content: "During the quarterly engineering retrospective, several teams shared schedule updates, hiring milestones, and office relocation plans for the upcoming semester.\n\n\
                      In the second portion of the meeting, managers walked through budget forecasts, vendor renewals, and travel reimbursement policies across regional offices.\n\n\
                      Finally, the storage infrastructure group presented its deep dive on erasure coding and Reed-Solomon parity shards. Migrating cold object storage from triple replication to erasure coding with Reed-Solomon parity shards reduced disk footprint by forty percent while preserving eleven-nines durability across availability zones. Automated background scrubbing continuously verifies checksums on Reed-Solomon parity shards to detect silent bit rot before data loss occurs.".into(),
            is_html: false,
            source_type: SourceType::Blog,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "erasure coding".into(),
                "reed-solomon parity shards".into(),
                "triple replication".into(),
                "silent bit rot".into(),
                "object storage".into(),
            ],
        },
        // Short noisy all-lowercase incident chat log (tests YAKE short-text & casing collapse!)
        LabeledDocument {
            content: "urgent: elasticsearch cluster red after jvm garbage collection pause, circuit breaker tripped on aggregation queries, bumping heap limit and disabling fielddata cache".into(),
            is_html: false,
            source_type: SourceType::Chat,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "elasticsearch cluster".into(),
                "garbage collection pause".into(),
                "circuit breaker".into(),
                "fielddata cache".into(),
            ],
        },
        LabeledDocument {
            content: "ci pipeline failing on cargo clippy after rustc 1.92 upgrade, borrow checker rejecting lifetime elision in async trait impl, pinning msrv in Cargo.toml".into(),
            is_html: false,
            source_type: SourceType::Chat,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "cargo clippy".into(),
                "borrow checker".into(),
                "lifetime elision".into(),
                "async trait".into(),
            ],
        },
    ]
}

fn english_test_junk_docs() -> Vec<LabeledDocument> {
    vec![
        LabeledDocument {
            content: "<html><head><title>404 Not Found</title></head><body><nav>Home About Pricing Sign In</nav><main><h1>404 Not Found</h1><p>The requested URL was not found on this server.</p></main><footer>Privacy Policy Terms</footer></body></html>".into(),
            is_html: true,
            source_type: SourceType::Generic,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![],
        },
        LabeledDocument {
            content: "<html><head><title>Cookie Preferences</title></head><body><div id='cookie-banner'>Manage your cookie preferences. Accept essential cookies or reject marketing trackers.</div></body></html>".into(),
            is_html: true,
            source_type: SourceType::Generic,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![],
        },
        LabeledDocument {
            content: "Thanks, merged!".into(),
            is_html: false,
            source_type: SourceType::Chat,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![],
        },
    ]
}

/// Multilingual zero-shot stress suite:
/// The GBDT ranker is NEVER trained on any of these languages (only English!)
/// to test true language-agnostic zero-shot transfer across 7 languages / 5 scripts.
fn multilingual_background_and_test() -> (Vec<LabeledDocument>, Vec<LabeledDocument>) {
    // Small unlabeled background docs per language so per-language RIDF/IDF buckets initialize
    let bg = vec![
        LabeledDocument {
            content: "Die Dokumentation beschreibt Grundlagen der Softwareentwicklung und allgemeine Hinweise für den Betrieb moderner Systeme im Alltag.".into(),
            is_html: false, source_type: SourceType::Docs, language_hint: Some("deu".into()), gold_keyphrases: vec![],
        },
        LabeledDocument {
            content: "In dieser Übersicht finden Entwickler allgemeine Informationen, Beispiele und Hinweise für die tägliche Arbeit mit verteilten Anwendungen.".into(),
            is_html: false, source_type: SourceType::Docs, language_hint: Some("deu".into()), gold_keyphrases: vec![],
        },
        LabeledDocument {
            content: "Esta documentación presenta conceptos generales, ejemplos prácticos y guías básicas para desarrolladores de aplicaciones modernas.".into(),
            is_html: false, source_type: SourceType::Docs, language_hint: Some("spa".into()), gold_keyphrases: vec![],
        },
        LabeledDocument {
            content: "Cette documentation présente des concepts généraux, des exemples pratiques et des guides de référence pour les développeurs.".into(),
            is_html: false, source_type: SourceType::Docs, language_hint: Some("fra".into()), gold_keyphrases: vec![],
        },
        LabeledDocument {
            content: "このドキュメントでは一般的なシステム開発の基礎知識と運用ガイドラインおよび設定手順について説明します。".into(),
            is_html: false, source_type: SourceType::Docs, language_hint: Some("jpn".into()), gold_keyphrases: vec![],
        },
        LabeledDocument {
            content: "本文档介绍现代软件系统的通用架构原则、配置指南以及日常运维实践参考示例。".into(),
            is_html: false, source_type: SourceType::Docs, language_hint: Some("cmn".into()), gold_keyphrases: vec![],
        },
        LabeledDocument {
            content: "يقدم هذا الدليل نظرة عامة على أساسيات تطوير البرمجيات الحديثة وإرشادات التشغيل اليومية للأنظمة التقنية.".into(),
            is_html: false, source_type: SourceType::Docs, language_hint: Some("ara".into()), gold_keyphrases: vec![],
        },
        LabeledDocument {
            content: "В данной документации описаны общие принципы разработки программного обеспечения, примеры настройки и рекомендации по эксплуатации.".into(),
            is_html: false, source_type: SourceType::Docs, language_hint: Some("rus".into()), gold_keyphrases: vec![],
        },
    ];

    let test = vec![
        // German (all nouns capitalized — tests YAKE casing trap!)
        LabeledDocument {
            content: wrap_html(
                "Quantenkryptografie und Post-Quanten-Verschlüsselung",
                "Schutz vor Quantencomputern durch Gitterbasierte Kryptografie.",
                "Post-Quanten-Verschlüsselung",
                &[
                    ("Übersicht", "Quantencomputer bedrohen klassische RSA-Verfahren. Die <strong>Post-Quanten-Verschlüsselung</strong> nutzt gitterbasierte Kryptografie für langfristige Datensicherheit."),
                    ("Schlüsselaustausch", "Standardisierte Algorithmen wie ML-KEM ermöglichen sicheren Schlüsselaustausch in TLS-Verbindungen ohne nennenswerte Latenz."),
                ],
                "TechDE",
                SourceType::Docs,
            ),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("deu".into()),
            gold_keyphrases: vec![
                "post-quanten-verschlüsselung".into(),
                "gitterbasierte kryptografie".into(),
                "ml-kem".into(),
                "schlüsselaustausch".into(),
            ],
        },
        // Spanish
        LabeledDocument {
            content: wrap_html(
                "Arquitectura de Bases de Datos Vectoriales con HNSW",
                "Búsqueda semántica rápida mediante índices HNSW y cuantización.",
                "Bases de Datos Vectoriales",
                &[
                    ("Introducción", "Las <strong>bases de datos vectoriales</strong> indexan incrustaciones densas para acelerar la búsqueda semántica a gran escala."),
                    ("Índices HNSW", "Los grafos jerárquicos HNSW reducen la latencia de consulta mientras la cuantización escalar disminuye el consumo de memoria RAM."),
                ],
                "DocsES",
                SourceType::Docs,
            ),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("spa".into()),
            gold_keyphrases: vec![
                "bases de datos vectoriales".into(),
                "búsqueda semántica".into(),
                "hnsw".into(),
                "cuantización escalar".into(),
            ],
        },
        // French
        LabeledDocument {
            content: wrap_html(
                "Optimisation de la Compilation Juste-à-Temps dans WebAssembly",
                "Réduire la latence grâce à la compilation JIT et au sandboxing.",
                "Compilation Juste-à-Temps WebAssembly",
                &[
                    ("Présentation", "La <strong>compilation juste-à-temps</strong> transforme le bytecode WebAssembly en code machine natif avec un démarrage quasi instantané."),
                    ("Isolation Mémoire", "L'isolation mémoire linéaire garantit l'exécution sécurisée des greffons tiers dans les environnements serverless."),
                ],
                "DocsFR",
                SourceType::Docs,
            ),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("fra".into()),
            gold_keyphrases: vec![
                "compilation juste-à-temps".into(),
                "webassembly".into(),
                "isolation mémoire".into(),
                "code machine natif".into(),
            ],
        },
        // Japanese (unsegmented, caseless, mixed Kanji + Katakana + Latin!)
        LabeledDocument {
            content: wrap_html(
                "分散データベースのレプリケーションとコンセンサス",
                "Raftアルゴリズムを用いた耐障害性と高可用性の設計。",
                "分散データベースのレプリケーション",
                &[
                    ("概要", "現代の<strong>分散データベース</strong>では、レプリケーションとRaftアルゴリズムにより高い耐障害性を実現します。"),
                    ("フェイルオーバー", "リーダー障害時に自動フェイルオーバーが実行され、コンセンサスを維持しながら書き込み処理を継続します。"),
                ],
                "TechJP",
                SourceType::Docs,
            ),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("jpn".into()),
            gold_keyphrases: vec![
                "分散データベース".into(),
                "レプリケーション".into(),
                "raft".into(),
                "耐障害性".into(),
                "フェイルオーバー".into(),
            ],
        },
        // Chinese (unsegmented, caseless!)
        LabeledDocument {
            content: wrap_html(
                "向量数据库与量化压缩技术",
                "使用HNSW索引与乘积量化加速向量检索。",
                "向量数据库与量化压缩",
                &[
                    ("概述", "现代<strong>向量数据库</strong>通过高维向量检索支持大规模语义搜索。向量数据库在生成式人工智能中至关重要。"),
                    ("索引优化", "结合HNSW索引与乘积量化压缩技术，可以在显著降低内存占用的同时保持极高的召回率。"),
                ],
                "TechCN",
                SourceType::Docs,
            ),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("cmn".into()),
            gold_keyphrases: vec![
                "向量数据库".into(),
                "向量检索".into(),
                "hnsw".into(),
                "乘积量化".into(),
                "语义搜索".into(),
            ],
        },
        // Arabic (RTL, caseless!)
        LabeledDocument {
            content: wrap_html(
                "خوارزميات الإجماع في قواعد البيانات الموزعة",
                "تحقيق التسامح مع الأعطال والتوافر العالي عبر بروتوكول Raft.",
                "قواعد البيانات الموزعة",
                &[
                    ("مقدمة", "تعتمد <strong>قواعد البيانات الموزعة</strong> الحديثة على خوارزميات الإجماع لضمان اتساق السجلات وتحقيق التسامح مع الأعطال."),
                    ("النسخ المتماثل", "يوفر النسخ المتماثل للسجلات عبر العقد حماية ضد فقدان البيانات ويضمن التوافر العالي للخدمات السحابية."),
                ],
                "TechAR",
                SourceType::Docs,
            ),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("ara".into()),
            gold_keyphrases: vec![
                "قواعد البيانات الموزعة".into(),
                "خوارزميات الإجماع".into(),
                "التسامح مع الأعطال".into(),
                "النسخ المتماثل".into(),
            ],
        },
        // Russian (Cyrillic, inflected!)
        LabeledDocument {
            content: wrap_html(
                "Оптимизация B-Tree индексов и кэширования в PostgreSQL",
                "Снижение фрагментации страниц и ускорение индексного поиска.",
                "Оптимизация B-Tree индексов",
                &[
                    ("Обзор", "В высоконагруженных системах <strong>B-Tree индексы</strong> ускоряют поиск по диапазонам, однако частые обновления вызывают фрагментацию страниц."),
                    ("Буферный кэш", "Грамотная настройка буферного кэша и сжатие префиксов уменьшают дисковый ввод-вывод и повышают пропускную способность базы данных."),
                ],
                "TechRU",
                SourceType::Docs,
            ),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("rus".into()),
            gold_keyphrases: vec![
                "b-tree индексы".into(),
                "фрагментацию страниц".into(),
                "буферного кэша".into(),
                "postgresql".into(),
            ],
        },
    ];

    (bg, test)
}

fn print_row(name: &str, s: &EvalSummary) {
    let ece_str = if s.ece.is_nan() {
        "  N/A ".to_string()
    } else {
        format!("{:.4}", s.ece)
    };
    let sep_str = if s.ece.is_nan() {
        "   N/A   ".to_string()
    } else {
        format!("{:.2}/{:.2}", s.mean_content_top1_score, s.mean_junk_top1_score)
    };
    println!(
        "| {:<36} | {:>5.3} | {:>5.3} | {:>5.3} | {:>6.3} | {:>5.3} | {:>5.0}% | {:>9} | {:>6} | {:>6.2} |",
        name,
        s.precision_at_5,
        s.f1_at_5,
        s.f1_at_10,
        s.ndcg_at_10,
        s.mrr,
        s.junk_abstention_rate * 100.0,
        sep_str,
        ece_str,
        s.avg_latency_ms
    );
}

fn print_table_header(title: &str) {
    println!("\n=== {} ===", title);
    println!(
        "| {:<36} | {:>5} | {:>5} | {:>5} | {:>6} | {:>5} | {:>6} | {:>9} | {:>6} | {:>6} |",
        "System / Variant", "P@5", "F1@5", "F1@10", "NDCG10", "MRR", "Abstn", "Cont/Junk", "ECE", "ms/doc"
    );
    println!(
        "|{:-<38}|{:-<7}|{:-<7}|{:-<7}|{:-<8}|{:-<7}|{:-<8}|{:-<11}|{:-<8}|{:-<8}|",
        "", "", "", "", "", "", "", "", "", ""
    );
}

fn main() {
    let train_docs = english_train_docs();
    let cal_docs = english_cal_docs();
    let test_html = english_test_html_docs();
    let test_plain = english_test_plain_docs();
    let test_junk = english_test_junk_docs();
    let (multi_bg, multi_test) = multilingual_background_and_test();

    let mut test_all_english = Vec::new();
    test_all_english.extend(test_html.clone());
    test_all_english.extend(test_plain.clone());
    test_all_english.extend(test_junk.clone());

    // Build shared extractor & ingest unlabeled background corpus (train + cal + multi_bg; NEVER test gold labels!)
    let mut cfg = Config::default();
    cfg.min_score = 0.18;
    let mut zero_shot_ext = Extractor::new(cfg.clone());
    for d in train_docs
        .iter()
        .chain(cal_docs.iter())
        .chain(multi_bg.iter())
    {
        zero_shot_ext.ingest_corpus_document(&d.as_input());
    }

    // Train L2-regularized Residual Logistic (Base + Residual Δ_html + Stratified Platt Calibration)
    // strictly on English train/cal (best for small/medium datasets & cross-lingual zero-shot transfer)
    let lr_cfg = TrainingConfig {
        model_kind: ModelKind::Logistic,
        calibration_method: CalibrationMethod::Platt,
        min_calibration_slice_samples: 35,
        ..TrainingConfig::default()
    };
    let trained_lr_ranker = Trainer::fit(&zero_shot_ext, &train_docs, &cal_docs, &lr_cfg)
        .expect("train residual logistic ranker");

    let trained_full = Extractor::new(cfg.clone())
        .with_corpus(zero_shot_ext.corpus.clone())
        .with_ranker(trained_lr_ranker);

    // Also train Residual GBDT on the same small 18-doc English split to compare honestly
    let gbdt_cfg = TrainingConfig {
        model_kind: ModelKind::Gbdt,
        calibration_method: CalibrationMethod::Platt,
        min_calibration_slice_samples: 35,
        ..TrainingConfig::default()
    };
    let trained_gbdt_ranker = Trainer::fit(&zero_shot_ext, &train_docs, &cal_docs, &gbdt_cfg)
        .expect("train residual gbdt ranker");
    let trained_gbdt = Extractor::new(cfg.clone())
        .with_corpus(zero_shot_ext.corpus.clone())
        .with_ranker(trained_gbdt_ranker);

    // Ablation: Trained Residual Logistic WITHOUT embeddings
    let mut no_emb_base = Extractor::new(cfg.clone());
    no_emb_base.enable_embeddings = false;
    for d in train_docs
        .iter()
        .chain(cal_docs.iter())
        .chain(multi_bg.iter())
    {
        no_emb_base.ingest_corpus_document(&d.as_input());
    }
    let no_emb_ranker = Trainer::fit(&no_emb_base, &train_docs, &cal_docs, &lr_cfg)
        .expect("train no-embed ranker");
    let trained_no_emb = no_emb_base.with_ranker(no_emb_ranker);

    // 1. Overall English Held-Out Test Set (HTML + Plain Text + Junk Abstention)
    print_table_header("OVERALL ENGLISH HELD-OUT TEST (HTML + Plain + Junk)");
    print_row("yake-rust (raw stripped HTML)", &eval_yake_baseline(&test_all_english, false));
    print_row("yake-rust (Readability-cleaned)", &eval_yake_baseline(&test_all_english, true));
    print_row("yake-next (zero-shot, base only)", &evaluate_extractor(&zero_shot_ext, &test_all_english, false));
    print_row("yake-next (zero-shot, base+HTML)", &evaluate_extractor(&zero_shot_ext, &test_all_english, true));
    print_row("yake-next (LR, base only)", &evaluate_extractor(&trained_full, &test_all_english, false));
    print_row("yake-next (LR, no-embed ablation)", &evaluate_extractor(&trained_no_emb, &test_all_english, true));
    print_row("yake-next (LR FULL: base+HTML+emb)", &evaluate_extractor(&trained_full, &test_all_english, true));
    print_row("yake-next (GBDT: base+HTML+emb)", &evaluate_extractor(&trained_gbdt, &test_all_english, true));

    // 2. Structured HTML Slice (Shows exact additive lift of Δ_html over identical base!)
    print_table_header("SLICE 1: STRUCTURED HTML ONLY (Docs, News, Blog, Product, Forum)");
    print_row("yake-rust (raw stripped HTML)", &eval_yake_baseline(&test_html, false));
    print_row("yake-rust (Readability-cleaned)", &eval_yake_baseline(&test_html, true));
    print_row("yake-next (LR, base only)", &evaluate_extractor(&trained_full, &test_html, false));
    print_row("yake-next (LR FULL: base+HTML)", &evaluate_extractor(&trained_full, &test_html, true));

    // 3. Unstructured Plain Text Slice (Academic, Late-Topic Long Doc, Short Noisy Lowercase Chat)
    print_table_header("SLICE 2: UNSTRUCTURED PLAIN TEXT (Academic, Long Late-Topic, Noisy Chat)");
    print_row("yake-rust (plain text)", &eval_yake_baseline(&test_plain, false));
    print_row("yake-next (zero-shot, base)", &evaluate_extractor(&zero_shot_ext, &test_plain, false));
    print_row("yake-next (LR, base)", &evaluate_extractor(&trained_full, &test_plain, true));

    // 4. Multilingual Zero-Shot Transfer (Trained ONLY on English -> Tested on DE, ES, FR, JA, ZH, AR, RU!)
    print_table_header("SLICE 3: MULTILINGUAL ZERO-SHOT TRANSFER (DE, ES, FR, JA, ZH, AR, RU)");
    print_row("yake-rust (raw stripped HTML)", &eval_yake_baseline(&multi_test, false));
    print_row("yake-rust (Readability-cleaned)", &eval_yake_baseline(&multi_test, true));
    print_row("yake-next (zero-shot, base+HTML)", &evaluate_extractor(&zero_shot_ext, &multi_test, true));
    print_row("yake-next (EN-trained LR, base)", &evaluate_extractor(&trained_full, &multi_test, false));
    print_row("yake-next (EN-trained LR FULL)", &evaluate_extractor(&trained_full, &multi_test, true));

    // 5. Qualitative spot-checks illustrating YAKE pitfalls vs yake-next
    println!("\n=== QUALITATIVE SPOT CHECKS ===");
    let spot_checks = [
        ("Clickbait Blog HTML (False Sharing)", &test_html[3]),
        ("Long Late-Topic Plain Text (Erasure Coding)", &test_plain[2]),
        ("Noisy Lowercase Chat Log (Elasticsearch)", &test_plain[3]),
        ("Junk 404 HTML Page (Abstention)", &test_junk[0]),
        ("Japanese HTML (Zero-Shot)", &multi_test[3]),
        ("German HTML (Zero-Shot, All-Nouns-Cap)", &multi_test[0]),
    ];

    let yake_cfg = yake_rust::Config {
        ngrams: 3,
        ..yake_rust::Config::default()
    };
    let en_sw = yake_rust::StopWords::predefined("en").unwrap();

    for (label, doc) in spot_checks {
        println!("\n--- {} ---", label);
        println!("Gold: {:?}", doc.gold_keyphrases);

        let raw_txt = if doc.is_html {
            strip_html_naive(&doc.content)
        } else {
            doc.content.clone()
        };
        let y_out: Vec<String> = yake_rust::get_n_best(5, &raw_txt, &en_sw, &yake_cfg)
            .into_iter()
            .map(|k| format!("{} ({:.3})", k.raw, k.score))
            .collect();
        println!("yake-rust top-5 : {:?}", y_out);

        let yn_out = trained_full.extract(&doc.as_input());
        let yn_fmt: Vec<String> = yn_out
            .keyphrases
            .iter()
            .take(5)
            .map(|k| format!("{} (p={:.2})", k.text, k.score))
            .collect();
        println!(
            "yake-next top-5 [lang={}, script={}]: {:?}",
            yn_out.language, yn_out.script, yn_fmt
        );
    }

    // Sanity check: verify plain-text vs HTML base parity on a sample
    let sample_plain = DocumentInput::plain_text(
        "Product Quantization compresses dense vectors using k-means centroids for billion-scale vector search.",
        SourceType::Academic,
    );
    let r_base = trained_full.extract_base_only(&sample_plain);
    let r_full = trained_full.extract(&sample_plain);
    assert_eq!(
        r_base.keyphrases.len(),
        r_full.keyphrases.len(),
        "base and full must be identical on unstructured plain text!"
    );
}
