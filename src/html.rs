use std::collections::HashMap;

use dom_smoothie::Readability;
use scraper::{ElementRef, Html, Node, Selector};

use crate::types::{DocQuality, ParsedDocument, TextBlock, ZoneKind};

/// HTML tags that are strictly non-content chrome/boilerplate and should be
/// ignored when extracting structural blocks.
const BOILERPLATE_TAGS: &[&str] = &[
    "script", "style", "noscript", "svg", "canvas", "iframe", "nav", "footer", "aside", "form",
    "button", "menu", "dialog", "template",
];

/// Class/ID substrings that strongly indicate navigation, cookie banners, ads,
/// or sidebar chrome in HTML documents.
const BOILERPLATE_ATTR_HINTS: &[&str] = &[
    "navbar",
    "nav-bar",
    "navigation",
    "sidebar",
    "side-bar",
    "footer",
    "cookie",
    "consent",
    "gdpr",
    "breadcrumb",
    "pagination",
    "share-buttons",
    "social-share",
    "related-posts",
    "advertisement",
    "promo-banner",
    "newsletter-signup",
    "comments-section",
];

/// Parse either structured HTML or plain text into clean, boilerplate-stripped
/// structural blocks (with explicit `section_id` grouping headings to their body
/// blocks) plus document quality metrics.
pub fn parse_document(content: &str, is_html: bool, url: Option<&str>) -> ParsedDocument {
    if !is_html {
        return parse_plain_text(content);
    }

    let raw_char_len = content.chars().count();
    let full_doc = Html::parse_document(content);

    let mut blocks: Vec<TextBlock> = Vec::new();
    let mut next_block_idx = 0usize;
    let mut current_section = 0usize;

    // 1. Extract high-signal document metadata (<title>, og:title, meta description)
    let title_text = extract_title(&full_doc);
    if !title_text.is_empty() {
        blocks.push(TextBlock {
            zone: ZoneKind::Title,
            text: title_text.clone(),
            block_index: next_block_idx,
            section_id: 0,
        });
        next_block_idx += 1;
    }

    if let Some(meta_desc) = extract_meta_description(&full_doc) {
        if !meta_desc.is_empty() && meta_desc != title_text {
            blocks.push(TextBlock {
                zone: ZoneKind::MetaDescription,
                text: meta_desc,
                block_index: next_block_idx,
                section_id: 0,
            });
            next_block_idx += 1;
        }
    }

    // 1b. Record text of explicitly tagged boilerplate nodes from the original DOM
    //     so even if Readability strips their `id`/`class` attributes, they never leak through.
    let boilerplate_texts = collect_boilerplate_texts(&full_doc);

    // 2. Run Readability (`dom_smoothie`) to isolate main content and strip
    //    navigation/sidebars/footers/boilerplate cleanly.
    let main_html_opt = extract_readability_html(content, url);

    // 3. Parse structural zones from the cleaned main content if Readability
    //    extracted substantial content, ALWAYS keeping boilerplate filtering active
    //    so cookie banners / nav divs surviving Readability are still removed.
    let mut body_blocks = Vec::new();
    if let Some(ref readable_html) = main_html_opt {
        let readable_doc = Html::parse_fragment(readable_html);
        collect_structured_blocks(
            &readable_doc,
            &mut body_blocks,
            &mut next_block_idx,
            &mut current_section,
            true,
            &boilerplate_texts,
        );
    }

    let readable_chars: usize = body_blocks.iter().map(|b| b.text.chars().count()).sum();
    if readable_chars < 40 {
        body_blocks.clear();
        current_section = 0;
        collect_structured_blocks(
            &full_doc,
            &mut body_blocks,
            &mut next_block_idx,
            &mut current_section,
            true,
            &boilerplate_texts,
        );
    }

    // Pull <h1> from the main document if Readability moved/removed it.
    let has_h1 = body_blocks.iter().any(|b| b.zone == ZoneKind::H1);
    if !has_h1 {
        if let Some(h1) = extract_first_non_boilerplate_h1(&full_doc) {
            if !h1.is_empty() {
                blocks.push(TextBlock {
                    zone: ZoneKind::H1,
                    text: h1,
                    block_index: next_block_idx,
                    section_id: 0,
                });
            }
        }
    }

    blocks.extend(body_blocks);

    let has_explicit_structure = blocks.iter().any(|b| {
        matches!(
            b.zone,
            ZoneKind::Title | ZoneKind::H1 | ZoneKind::H2 | ZoneKind::H3
        )
    });

    let body_text = blocks
        .iter()
        .filter(|b| {
            matches!(
                b.zone,
                ZoneKind::H1 | ZoneKind::H2 | ZoneKind::H3 | ZoneKind::Body
            )
        })
        .map(|b| b.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");

    let all_text_for_stats = if body_text.trim().is_empty() {
        title_text.clone()
    } else {
        body_text.clone()
    };

    let main_char_len = all_text_for_stats.chars().count();
    let visible_raw_len = count_visible_text_chars(&full_doc)
        .max(main_char_len)
        .max(1);
    let boilerplate_ratio = (1.0 - (main_char_len as f64 / visible_raw_len as f64)).clamp(0.0, 1.0);
    let lexical_entropy = compute_char_word_entropy(&all_text_for_stats);
    let section_count = (current_section + 1).max(1);

    let quality = DocQuality {
        is_html: true,
        has_explicit_structure,
        raw_char_len,
        main_char_len,
        boilerplate_ratio,
        block_count: blocks.len(),
        section_count,
        token_count: 0,
        lexical_entropy,
    };

    ParsedDocument {
        blocks,
        title_text,
        body_text: all_text_for_stats,
        quality,
    }
}

/// Parse plain/unstructured text into paragraph blocks, detecting optional
/// lightweight Markdown headings while preserving `is_html = false`.
fn parse_plain_text(content: &str) -> ParsedDocument {
    let raw_char_len = content.chars().count();
    let mut blocks = Vec::new();
    let mut title_text = String::new();
    let mut current_section = 0usize;
    let mut has_explicit_structure = false;

    let raw_paragraphs: Vec<String> = if content.contains("\n\n") {
        content
            .split("\n\n")
            .map(normalize_whitespace)
            .filter(|s| !s.is_empty())
            .collect()
    } else {
        content
            .lines()
            .map(normalize_whitespace)
            .filter(|s| !s.is_empty())
            .collect()
    };

    let total_paras = raw_paragraphs.len();

    for (i, para) in raw_paragraphs.into_iter().enumerate() {
        if let Some(rest) = para.strip_prefix("# ") {
            let clean = rest.trim().to_string();
            if title_text.is_empty() {
                title_text = clean.clone();
            }
            current_section += 1;
            has_explicit_structure = true;
            blocks.push(TextBlock {
                zone: ZoneKind::H1,
                text: clean,
                block_index: i,
                section_id: current_section,
            });
        } else if let Some(rest) = para.strip_prefix("## ") {
            current_section += 1;
            has_explicit_structure = true;
            blocks.push(TextBlock {
                zone: ZoneKind::H2,
                text: rest.trim().to_string(),
                block_index: i,
                section_id: current_section,
            });
        } else if let Some(rest) = para.strip_prefix("### ") {
            current_section += 1;
            has_explicit_structure = true;
            blocks.push(TextBlock {
                zone: ZoneKind::H3,
                text: rest.trim().to_string(),
                block_index: i,
                section_id: current_section,
            });
        } else {
            // In multi-paragraph plain text, if the very first block is a short
            // standalone title-like line (no terminal sentence period, <= 90 chars),
            // treat it as an implicit lead heading so structured/unstructured parity holds.
            let is_implicit_title = i == 0
                && total_paras >= 3
                && para.chars().count() <= 90
                && !para.ends_with('.')
                && !para.ends_with('。')
                && !para.ends_with('?')
                && !para.ends_with('!');

            if is_implicit_title {
                title_text = para.clone();
                has_explicit_structure = true;
                blocks.push(TextBlock {
                    zone: ZoneKind::H1,
                    text: para,
                    block_index: i,
                    section_id: 0,
                });
            } else {
                blocks.push(TextBlock {
                    zone: ZoneKind::Body,
                    text: para,
                    block_index: i,
                    section_id: current_section,
                });
            }
        }
    }

    let body_text = blocks
        .iter()
        .map(|b| b.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let main_char_len = body_text.chars().count();
    let lexical_entropy = compute_char_word_entropy(&body_text);
    let section_count = (current_section + 1).max(1);

    ParsedDocument {
        quality: DocQuality {
            is_html: false,
            has_explicit_structure,
            raw_char_len,
            main_char_len,
            boilerplate_ratio: 0.0,
            block_count: blocks.len(),
            section_count,
            token_count: 0,
            lexical_entropy,
        },
        blocks,
        title_text,
        body_text,
    }
}

fn extract_readability_html(html: &str, url: Option<&str>) -> Option<String> {
    let mut reader = Readability::new(html, url, None).ok()?;
    let article = reader.parse().ok()?;
    let content = article.content.to_string();
    if content.trim().is_empty() {
        None
    } else {
        Some(content)
    }
}

fn extract_title(doc: &Html) -> String {
    if let Ok(sel) = Selector::parse("meta[property='og:title']") {
        if let Some(el) = doc.select(&sel).next() {
            if let Some(content) = el.value().attr("content") {
                let clean = clean_title_suffix(&normalize_whitespace(content));
                if !clean.is_empty() {
                    return clean;
                }
            }
        }
    }
    if let Ok(sel) = Selector::parse("title") {
        if let Some(el) = doc.select(&sel).next() {
            let text: String = el.text().collect();
            let clean = clean_title_suffix(&normalize_whitespace(&text));
            if !clean.is_empty() {
                return clean;
            }
        }
    }
    String::new()
}

/// Strip trailing site brand suffixes like " | Example News" or " - Acme Docs"
/// from `<title>` tags so brand names don't hijack top keyword slots.
fn clean_title_suffix(title: &str) -> String {
    for sep in [" | ", " — ", " – ", " :: "] {
        if let Some((left, right)) = title.rsplit_once(sep) {
            if left.chars().count() >= 10 && right.chars().count() <= 35 {
                return left.trim().to_string();
            }
        }
    }
    title.to_string()
}

fn extract_meta_description(doc: &Html) -> Option<String> {
    for query in [
        "meta[name='description']",
        "meta[property='og:description']",
    ] {
        if let Ok(sel) = Selector::parse(query) {
            if let Some(el) = doc.select(&sel).next() {
                if let Some(content) = el.value().attr("content") {
                    let clean = normalize_whitespace(content);
                    if !clean.is_empty() {
                        return Some(clean);
                    }
                }
            }
        }
    }
    None
}

fn extract_first_non_boilerplate_h1(doc: &Html) -> Option<String> {
    let sel = Selector::parse("h1").ok()?;
    for el in doc.select(&sel) {
        if !has_boilerplate_ancestor(el) {
            let txt = normalize_whitespace(&el.text().collect::<String>());
            if !txt.is_empty() {
                return Some(txt);
            }
        }
    }
    None
}

fn collect_boilerplate_texts(doc: &Html) -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(sel) = Selector::parse("body *") {
        for el in doc.select(&sel) {
            if is_boilerplate_element(el) {
                let txt = normalize_whitespace(&el.text().collect::<String>());
                if txt.chars().count() >= 12 {
                    out.push(txt);
                }
            }
        }
    }
    out
}

fn is_known_boilerplate_text(text: &str, boilerplate_texts: &[String]) -> bool {
    if text.chars().count() < 8 {
        return false;
    }
    boilerplate_texts
        .iter()
        .any(|bp| bp == text || (text.len() >= 16 && bp.contains(text)))
}

fn collect_structured_blocks(
    doc: &Html,
    out: &mut Vec<TextBlock>,
    next_idx: &mut usize,
    current_section: &mut usize,
    filter_boilerplate: bool,
    boilerplate_texts: &[String],
) {
    let block_selector = Selector::parse(
        "h1, h2, h3, h4, p, li, blockquote, pre, td, th, dt, dd, figcaption",
    )
    .expect("valid CSS selector");
    let emphasis_selector = Selector::parse("strong, b, em, code").expect("valid selector");
    let anchor_selector = Selector::parse("a").expect("valid selector");

    let mut seen_texts: HashMap<String, ()> = HashMap::new();

    for el in doc.select(&block_selector) {
        if filter_boilerplate && (is_boilerplate_element(el) || has_boilerplate_ancestor(el)) {
            continue;
        }
        if el.value().name() == "li" && has_child_block(el) {
            continue;
        }

        let tag = el.value().name();
        let zone = match tag {
            "h1" => ZoneKind::H1,
            "h2" => ZoneKind::H2,
            "h3" | "h4" | "th" | "dt" => ZoneKind::H3,
            _ => ZoneKind::Body,
        };

        let text = extract_clean_element_text(el);
        if text.is_empty()
            || seen_texts.contains_key(&text)
            || (filter_boilerplate && is_known_boilerplate_text(&text, boilerplate_texts))
        {
            continue;
        }
        seen_texts.insert(text.clone(), ());

        // Advance section ID whenever a structural heading starts a new section
        // so downstream features can measure heading <-> section-body alignment.
        if matches!(zone, ZoneKind::H1 | ZoneKind::H2 | ZoneKind::H3) {
            *current_section += 1;
        }

        let block_idx = *next_idx;
        *next_idx += 1;
        let sec_id = *current_section;

        out.push(TextBlock {
            zone,
            text,
            block_index: block_idx,
            section_id: sec_id,
        });

        if zone == ZoneKind::Body {
            for em in el.select(&emphasis_selector) {
                let em_txt = normalize_whitespace(&em.text().collect::<String>());
                if !em_txt.is_empty() && em_txt.chars().count() <= 80 {
                    out.push(TextBlock {
                        zone: ZoneKind::Emphasis,
                        text: em_txt,
                        block_index: block_idx,
                        section_id: sec_id,
                    });
                }
            }
            for a in el.select(&anchor_selector) {
                let a_txt = normalize_whitespace(&a.text().collect::<String>());
                if !a_txt.is_empty() && a_txt.chars().count() <= 60 {
                    out.push(TextBlock {
                        zone: ZoneKind::Anchor,
                        text: a_txt,
                        block_index: block_idx,
                        section_id: sec_id,
                    });
                }
            }
        }
    }

    if out.is_empty() {
        if let Ok(body_sel) = Selector::parse("body") {
            if let Some(body) = doc.select(&body_sel).next() {
                let txt = extract_clean_element_text(body);
                if !txt.is_empty() {
                    out.push(TextBlock {
                        zone: ZoneKind::Body,
                        text: txt,
                        block_index: *next_idx,
                        section_id: *current_section,
                    });
                    *next_idx += 1;
                }
            }
        }
    }
}

fn has_child_block(el: ElementRef<'_>) -> bool {
    el.children().any(|c| {
        matches!(
            c.value(),
            Node::Element(e) if matches!(e.name(), "p" | "ul" | "ol" | "div" | "blockquote")
        )
    })
}

fn is_boilerplate_element(el: ElementRef<'_>) -> bool {
    let val = el.value();
    if BOILERPLATE_TAGS.contains(&val.name()) {
        return true;
    }
    if let Some(role) = val.attr("role") {
        if matches!(
            role.to_ascii_lowercase().as_str(),
            "navigation" | "banner" | "contentinfo" | "complementary" | "search" | "dialog"
        ) {
            return true;
        }
    }
    if val.attr("aria-hidden") == Some("true") || val.attr("hidden").is_some() {
        return true;
    }
    for attr in ["class", "id"] {
        if let Some(v) = val.attr(attr) {
            let lower = v.to_ascii_lowercase();
            if BOILERPLATE_ATTR_HINTS.iter().any(|h| lower.contains(h)) {
                return true;
            }
        }
    }
    false
}

fn has_boilerplate_ancestor(el: ElementRef<'_>) -> bool {
    let mut cur = el.parent();
    while let Some(node) = cur {
        if let Some(parent_el) = ElementRef::wrap(node) {
            if is_boilerplate_element(parent_el) {
                return true;
            }
        }
        cur = node.parent();
    }
    false
}

fn extract_clean_element_text(el: ElementRef<'_>) -> String {
    let mut buf = String::new();
    fn walk(el: ElementRef<'_>, buf: &mut String) {
        for child in el.children() {
            match child.value() {
                Node::Text(t) => {
                    buf.push_str(&t.text);
                }
                Node::Element(e) => {
                    if BOILERPLATE_TAGS.contains(&e.name()) {
                        continue;
                    }
                    if let Some(child_el) = ElementRef::wrap(child) {
                        if matches!(e.name(), "br" | "td" | "th" | "li" | "p" | "div") {
                            buf.push(' ');
                        }
                        walk(child_el, buf);
                        if matches!(e.name(), "br" | "td" | "th" | "li" | "p" | "div") {
                            buf.push(' ');
                        }
                    }
                }
                _ => {}
            }
        }
    }
    walk(el, &mut buf);
    normalize_whitespace(&buf)
}

fn count_visible_text_chars(doc: &Html) -> usize {
    let mut total = 0usize;
    if let Ok(sel) = Selector::parse("body") {
        if let Some(body) = doc.select(&sel).next() {
            fn walk(el: ElementRef<'_>, total: &mut usize) {
                for child in el.children() {
                    match child.value() {
                        Node::Text(t) => {
                            *total += t.text.split_whitespace().map(str::len).sum::<usize>();
                        }
                        Node::Element(e) => {
                            if matches!(e.name(), "script" | "style" | "noscript" | "svg") {
                                continue;
                            }
                            if let Some(child_el) = ElementRef::wrap(child) {
                                walk(child_el, total);
                            }
                        }
                        _ => {}
                    }
                }
            }
            walk(body, &mut total);
        }
    }
    total
}

/// Strip HTML naively (retaining nav/footer/sidebar text) for fair baseline
/// comparison against plain-text extractors like YAKE.
pub fn strip_html_naive(html: &str) -> String {
    let doc = Html::parse_document(html);
    if let Ok(sel) = Selector::parse("body") {
        if let Some(body) = doc.select(&sel).next() {
            let mut buf = String::new();
            fn walk(el: ElementRef<'_>, buf: &mut String) {
                for child in el.children() {
                    match child.value() {
                        Node::Text(t) => {
                            buf.push_str(&t.text);
                            buf.push(' ');
                        }
                        Node::Element(e) => {
                            if matches!(e.name(), "script" | "style" | "noscript" | "svg") {
                                continue;
                            }
                            if let Some(child_el) = ElementRef::wrap(child) {
                                walk(child_el, buf);
                            }
                        }
                        _ => {}
                    }
                }
            }
            walk(body, &mut buf);
            return normalize_whitespace(&buf);
        }
    }
    normalize_whitespace(html)
}

pub fn normalize_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn compute_char_word_entropy(text: &str) -> f64 {
    let mut counts: HashMap<char, usize> = HashMap::new();
    let mut total = 0usize;
    for ch in text.chars() {
        if !ch.is_whitespace() {
            for lc in ch.to_lowercase() {
                *counts.entry(lc).or_insert(0) += 1;
                total += 1;
            }
        }
    }
    if total == 0 {
        return 0.0;
    }
    let total_f = total as f64;
    let mut entropy = 0.0;
    for &c in counts.values() {
        let p = c as f64 / total_f;
        entropy -= p * p.log2();
    }
    entropy
}
