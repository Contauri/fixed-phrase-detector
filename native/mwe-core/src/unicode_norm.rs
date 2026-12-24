use serde::{Deserialize, Serialize};
use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::UnicodeNormalization;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurfaceToken {
    pub id: i32,
    pub form: String,
    #[serde(rename = "isPunct")]
    pub is_punct: bool,
}

#[inline]
pub fn is_combining(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
    )
}

#[inline]
fn is_decimal_digit(c: char) -> bool {
    matches!(get_general_category(c), GeneralCategory::DecimalNumber)
}

#[inline]
fn is_word_letter(c: char) -> bool {
    let cat = get_general_category(c);
    matches!(
        cat,
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
            | GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
    )
}

#[inline]
fn is_word_char(c: char) -> bool {
    is_word_letter(c)
        || is_decimal_digit(c)
        || matches!(get_general_category(c), GeneralCategory::ConnectorPunctuation)
}

#[inline]
fn is_word_joiner(c: char) -> bool {
    matches!(c, '\u{00B7}' | '\'' | '\u{2019}' | '-')
}

#[inline]
fn is_num_joiner(c: char) -> bool {
    matches!(c, '.' | ',' | ':' | '/' | '-')
}

/// Normalize one word identically to `stage1_matcher.py::norm_word`.
/// Strips combining acute (\u0301) only on Cyrillic base characters.
pub fn norm_word(text: &str) -> String {
    let replaced = text.replace('\u{0130}', "i");
    let mut filtered = String::with_capacity(replaced.len());
    let mut last_base: Option<char> = None;
    for ch in replaced.nfd() {
        if ch == '\u{0301}' {
            if let Some(base) = last_base {
                if ('\u{0400}'..='\u{04FF}').contains(&base) {
                    continue;
                }
            }
        }
        if !is_combining(ch) {
            last_base = Some(ch);
        }
        filtered.push(ch);
    }
    filtered
        .nfc()
        .collect::<String>()
        .replace('\u{2019}', "'")
        .replace('\u{2018}', "'")
        .to_lowercase()
}

/// Tokenize text identically to `stage1_matcher.py::SURFACE_RE`.
pub fn tokenize_surface(text: &str) -> Vec<SurfaceToken> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;
    let mut next_id: i32 = 1;

    while i < n {
        let c = chars[i];
        if is_word_letter(c) {
            let start = i;
            i += 1;
            while i < n && is_word_letter(chars[i]) {
                i += 1;
            }
            while i + 1 < n && is_word_joiner(chars[i]) && is_word_letter(chars[i + 1]) {
                i += 1;
                while i < n && is_word_letter(chars[i]) {
                    i += 1;
                }
            }
            let form: String = chars[start..i].iter().collect();
            let is_punct = !form.chars().any(is_word_char);
            out.push(SurfaceToken {
                id: next_id,
                form,
                is_punct,
            });
            next_id += 1;
        } else if is_decimal_digit(c) {
            let start = i;
            i += 1;
            while i < n && is_decimal_digit(chars[i]) {
                i += 1;
            }
            while i + 1 < n && is_num_joiner(chars[i]) && is_decimal_digit(chars[i + 1]) {
                i += 1;
                while i < n && is_decimal_digit(chars[i]) {
                    i += 1;
                }
            }
            let form: String = chars[start..i].iter().collect();
            out.push(SurfaceToken {
                id: next_id,
                form,
                is_punct: false,
            });
            next_id += 1;
        } else if !c.is_whitespace() && !is_word_char(c) {
            out.push(SurfaceToken {
                id: next_id,
                form: c.to_string(),
                is_punct: true,
            });
            next_id += 1;
            i += 1;
        } else {
            i += 1;
        }
    }
    out
}

#[inline]
fn is_semicolon_token(tok: &SurfaceToken) -> bool {
    tok.is_punct && tok.form.contains(';')
}

pub fn split_semicolon_clauses(tokens: &[SurfaceToken]) -> Vec<Vec<SurfaceToken>> {
    if !tokens.iter().any(is_semicolon_token) {
        return if tokens.is_empty() {
            Vec::new()
        } else {
            vec![tokens.to_vec()]
        };
    }
    let mut clauses = Vec::new();
    let mut cur = Vec::new();
    for tok in tokens {
        if is_semicolon_token(tok) {
            if !cur.is_empty() {
                clauses.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(tok.clone());
        }
    }
    if !cur.is_empty() {
        clauses.push(cur);
    }
    clauses
}

/// Return the `;`-delimited clause containing `tap_index`, mirroring `SentencePhraseResolver.kt`.
pub fn clause_slice_for(tokens: &[SurfaceToken], tap_index: i32) -> &[SurfaceToken] {
    if tokens.is_empty() || tap_index < 0 || (tap_index as usize) >= tokens.len() {
        return tokens;
    }
    if !tokens.iter().any(is_semicolon_token) {
        return tokens;
    }
    let tap = tap_index as usize;
    let mut start = 0usize;
    for i in (0..=tap).rev() {
        if is_semicolon_token(&tokens[i]) {
            start = i + 1;
            break;
        }
    }
    let mut end = tokens.len();
    for (i, tok) in tokens.iter().enumerate().skip(tap + 1) {
        if is_semicolon_token(tok) {
            end = i;
            break;
        }
    }
    if start < end {
        &tokens[start..end]
    } else {
        tokens
    }
}
