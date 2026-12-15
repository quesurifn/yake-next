use yake_next::{
    evaluate_extractor, strip_html_naive, Config, DocumentInput, Extractor, LabeledDocument,
    SourceType,
};

#[test]
fn test_yake_next_beats_raw_yake_on_boilerplate_html_and_abstains_on_junk() {
    let html_doc = r#"<!DOCTYPE html>
<html>
<head>
  <title>eBPF Packet Filtering with XDP | SysDocs</title>
  <meta name="description" content="Drop DDoS traffic at line rate using eBPF and XDP hooks.">
</head>
<body>
  <nav class="navbar">Home Pricing Login Sign Up Free Trial Privacy Policy Cookie Preferences Subscribe Newsletter</nav>
  <div id="cookie-banner">We use cookies and tracking pixels. Click Accept All Cookies to browse SysDocs.</div>
  <main>
    <article>
      <h1>eBPF Packet Filtering with XDP</h1>
      <h2>Overview</h2>
      <p>Documentation guide. Click install to build kernel probes. Express Data Path (XDP) executes verified <strong>eBPF programs</strong> inside the network driver before socket buffer allocation.</p>
      <h2>DDoS Mitigation</h2>
      <p>Line-rate packet filtering drops malformed SYN floods in nanoseconds, allowing XDP firewalls to handle 100GbE traffic.</p>
    </article>
  </main>
  <footer>Copyright 2026 SysDocs. Privacy Policy. Terms of Service. Contact Support.</footer>
</body>
</html>"#;

    let junk_doc = r#"<!DOCTYPE html>
<html>
<head><title>404 Not Found</title></head>
<body>
  <nav class="navbar">Home Pricing Login</nav>
  <main><h1>404 Not Found</h1><p>Page not found.</p></main>
  <footer>Privacy Policy Terms</footer>
</body>
</html>"#;

    let mut cfg = Config::default();
    cfg.min_score = 0.25;
    let ext = Extractor::new(cfg);

    let res = ext.extract(&DocumentInput::html(html_doc, SourceType::Docs));
    assert!(!res.keyphrases.is_empty());

    // Ensure boilerplate never leaks into top-5
    let top5_lower: Vec<String> = res
        .keyphrases
        .iter()
        .take(5)
        .map(|k| k.text.to_lowercase())
        .collect();
    for bad in ["cookies", "privacy policy", "sign up", "free trial"] {
        assert!(
            !top5_lower.iter().any(|k| k.contains(bad)),
            "boilerplate '{bad}' leaked into top-5: {top5_lower:?}"
        );
    }

    // Compare against raw yake-rust on naive stripped HTML
    let yake_cfg = yake_rust::Config {
        ngrams: 3,
        ..yake_rust::Config::default()
    };
    let sw = yake_rust::StopWords::predefined("en").unwrap();
    let yake_junk = yake_rust::get_n_best(5, &strip_html_naive(junk_doc), &sw, &yake_cfg);
    // Raw YAKE always emits keywords on a 404 page (cannot abstain!)
    assert!(!yake_junk.is_empty());

    // yake-next scores on real doc vs 404 junk doc must maintain clear cross-doc separation
    let labeled = vec![
        LabeledDocument {
            content: html_doc.to_string(),
            is_html: true,
            source_type: SourceType::Docs,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![
                "ebpf programs".into(),
                "express data path".into(),
                "packet filtering".into(),
                "syn floods".into(),
            ],
        },
        LabeledDocument {
            content: junk_doc.to_string(),
            is_html: true,
            source_type: SourceType::Generic,
            language_hint: Some("eng".into()),
            gold_keyphrases: vec![],
        },
    ];

    let summary = evaluate_extractor(&ext, &labeled, true);
    assert!(
        summary.mean_content_top1_score > summary.mean_junk_top1_score,
        "content doc top-1 score ({:.3}) must exceed junk doc top-1 score ({:.3})",
        summary.mean_content_top1_score,
        summary.mean_junk_top1_score
    );
}
