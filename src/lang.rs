use serde::{Deserialize, Serialize};
use whatlang::{Detector, Lang, Script};

/// Detected language, script, and universal typographic properties.
///
/// Using script properties instead of hardcoded language rules keeps the pipeline
/// language-agnostic (e.g., caseless scripts never suffer from YAKE's casing penalty,
/// and German's noun capitalization does not distort scoring).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LangInfo {
    /// ISO 639-3 code (e.g. `"eng"`, `"deu"`, `"jpn"`, `"cmn"`, `"ara"`, `"und"`).
    pub lang_code: String,
    /// Human-readable script family name.
    pub script_name: String,
    /// Script family index for numeric model features.
    pub script_id: usize,
    /// Detector confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Whether the script uses bicameral letter casing (Latin, Cyrillic, Greek).
    pub has_case: bool,
    /// Whether words are normally separated by spaces.
    pub is_whitespace_delimited: bool,
    /// Whether the language capitalizes all nouns (e.g. German), reducing casing signal.
    pub capitalizes_all_nouns: bool,
}

impl LangInfo {
    pub fn unknown() -> Self {
        Self {
            lang_code: "und".to_string(),
            script_name: "Unknown".to_string(),
            script_id: 0,
            confidence: 0.0,
            has_case: true,
            is_whitespace_delimited: true,
            capitalizes_all_nouns: false,
        }
    }
}

/// Detect language and script properties for a text snippet, with optional ISO 639-3 override.
pub fn detect_language(text: &str, hint: Option<&str>) -> LangInfo {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return LangInfo::unknown();
    }

    let detector = Detector::new();
    let detected = detector.detect(trimmed);

    // Also inspect Unicode character script distribution directly so short texts
    // or CJK/Arabic snippets get reliable script flags even if `whatlang` is uncertain.
    let script_from_chars = dominant_script_from_chars(trimmed);

    let (lang_code, script, confidence) = match detected {
        Some(info) => {
            let code = hint
                .map(|h| h.to_lowercase())
                .unwrap_or_else(|| info.lang().code().to_string());
            let conf = if hint.is_some() {
                1.0
            } else {
                info.confidence().clamp(0.0, 1.0)
            };
            (code, info.script(), conf)
        }
        None => {
            let code = hint
                .map(|h| h.to_lowercase())
                .unwrap_or_else(|| fallback_lang_for_script(script_from_chars).to_string());
            let conf = if hint.is_some() { 1.0 } else { 0.35 };
            (code, script_from_chars, conf)
        }
    };

    // If whatlang returned Latin on a mostly CJK text or vice versa, prefer actual script
    let effective_script = if script_from_chars != Script::Latin && script == Script::Latin {
        script_from_chars
    } else {
        script
    };

    let (script_name, script_id, has_case, is_whitespace_delimited) =
        script_properties(effective_script);

    let capitalizes_all_nouns = matches!(lang_code.as_str(), "deu" | "de" | "ltz");

    LangInfo {
        lang_code,
        script_name: script_name.to_string(),
        script_id,
        confidence,
        has_case,
        is_whitespace_delimited,
        capitalizes_all_nouns,
    }
}

fn script_properties(script: Script) -> (&'static str, usize, bool, bool) {
    match script {
        Script::Latin => ("Latin", 1, true, true),
        Script::Cyrillic => ("Cyrillic", 2, true, true),
        Script::Greek => ("Greek", 3, true, true),
        Script::Arabic => ("Arabic", 4, false, true),
        Script::Hebrew => ("Hebrew", 5, false, true),
        Script::Devanagari => ("Devanagari", 6, false, true),
        Script::Mandarin => ("CJK", 7, false, false),
        Script::Hiragana | Script::Katakana => ("Japanese", 8, false, false),
        Script::Hangul => ("Hangul", 9, false, true),
        Script::Thai => ("Thai", 10, false, false),
        _ => ("Other", 11, false, true),
    }
}

fn fallback_lang_for_script(script: Script) -> &'static str {
    match script {
        Script::Mandarin => Lang::Cmn.code(),
        Script::Hiragana | Script::Katakana => Lang::Jpn.code(),
        Script::Hangul => Lang::Kor.code(),
        Script::Arabic => Lang::Ara.code(),
        Script::Hebrew => Lang::Heb.code(),
        Script::Cyrillic => Lang::Rus.code(),
        Script::Greek => Lang::Ell.code(),
        Script::Thai => Lang::Tha.code(),
        Script::Devanagari => Lang::Hin.code(),
        _ => "und",
    }
}

/// Fast character-level script majority scan to guarantee correct script flags
/// even on short snippets or mixed-script technical text (e.g., Japanese + English).
fn dominant_script_from_chars(text: &str) -> Script {
    let mut latin = 0usize;
    let mut cyrillic = 0usize;
    let mut arabic = 0usize;
    let mut cjk = 0usize;
    let mut kana = 0usize;
    let mut hangul = 0usize;
    let mut thai = 0usize;
    let mut devanagari = 0usize;
    let mut hebrew = 0usize;
    let mut greek = 0usize;

    for ch in text.chars() {
        let cp = ch as u32;
        if (0x3040..=0x30FF).contains(&cp) {
            kana += 1;
        } else if (0x4E00..=0x9FFF).contains(&cp) || (0x3400..=0x4DBF).contains(&cp) {
            cjk += 1;
        } else if (0xAC00..=0xD7AF).contains(&cp) {
            hangul += 1;
        } else if (0x0600..=0x06FF).contains(&cp) || (0x0750..=0x077F).contains(&cp) {
            arabic += 1;
        } else if (0x0590..=0x05FF).contains(&cp) {
            hebrew += 1;
        } else if (0x0400..=0x04FF).contains(&cp) {
            cyrillic += 1;
        } else if (0x0370..=0x03FF).contains(&cp) {
            greek += 1;
        } else if (0x0E00..=0x0E7F).contains(&cp) {
            thai += 1;
        } else if (0x0900..=0x097F).contains(&cp) {
            devanagari += 1;
        } else if ch.is_alphabetic() {
            latin += 1;
        }
    }

    // Japanese contains Kanji (CJK) + Kana; presence of meaningful Kana marks Japanese.
    if kana >= 3 && (kana + cjk) * 3 >= latin {
        return Script::Hiragana;
    }

    let counts = [
        (Script::Mandarin, cjk * 2), // CJK chars carry ~2x information per char vs Latin
        (Script::Hangul, hangul * 2),
        (Script::Arabic, arabic),
        (Script::Cyrillic, cyrillic),
        (Script::Devanagari, devanagari),
        (Script::Hebrew, hebrew),
        (Script::Thai, thai * 2),
        (Script::Greek, greek),
        (Script::Latin, latin),
    ];

    counts
        .into_iter()
        .max_by_key(|&(_, count)| count)
        .filter(|&(_, count)| count > 0)
        .map(|(s, _)| s)
        .unwrap_or(Script::Latin)
}

/// True if a character belongs to an unsegmented East/Southeast Asian script.
pub fn is_unsegmented_char(ch: char) -> bool {
    let cp = ch as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x3040..=0x30FF).contains(&cp)
        || (0x0E00..=0x0E7F).contains(&cp)
}
