pub mod backing;
pub mod emb4;
pub mod ffi;
#[cfg(feature = "jni")]
pub mod jni_bridge;
pub mod mbpe;
pub mod mwe1;
pub mod stage1;
pub mod unicode_norm;

#[cfg(test)]
mod tests {
    use super::emb4::f16_bits_to_f32;
    use super::unicode_norm::{clause_slice_for, norm_word, split_semicolon_clauses, tokenize_surface};

    #[test]
    fn norm_word_strips_only_cyrillic_acute_and_normalizes_quotes() {
        assert_eq!(norm_word("поча\u{0301}ти"), "почати");
        assert_eq!(norm_word("приве\u{0301}т"), "привет");
        assert_eq!(norm_word("cafe\u{0301}"), "café");
        assert_eq!(norm_word("si\u{0301}"), "sí");
        assert_eq!(norm_word("da\u{0301}"), "dá");
        assert_eq!(norm_word("can\u{2019}t"), "can't");
        assert_eq!(norm_word("d\u{2018}accord"), "d'accord");
        assert_eq!(norm_word("İ"), "i");
    }

    #[test]
    fn semicolon_clause_slice_and_split() {
        let toks = tokenize_surface("He had given up; he had lost desire; he left.");
        let clauses = split_semicolon_clauses(&toks);
        assert_eq!(clauses.len(), 3);
        let forms0: Vec<&str> = clauses[0].iter().map(|t| t.form.as_str()).collect();
        assert_eq!(forms0, vec!["He", "had", "given", "up"]);
        let tap_idx = toks.iter().position(|t| t.form == "given").unwrap() as i32;
        let sl = clause_slice_for(&toks, tap_idx);
        let sl_forms: Vec<&str> = sl.iter().map(|t| t.form.as_str()).collect();
        assert_eq!(sl_forms, vec!["He", "had", "given", "up"]);
        assert_eq!(clause_slice_for(&toks, -1).len(), toks.len());
    }

    #[test]
    fn f16_conversion_matches_ieee754() {
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f16_bits_to_f32(0xBC00), -1.0);
        assert_eq!(f16_bits_to_f32(0x3800), 0.5);
        assert_eq!(f16_bits_to_f32(0x0400), 2.0f32.powi(-14));
    }
}
