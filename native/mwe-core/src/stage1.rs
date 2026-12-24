use std::collections::{BTreeMap, HashMap, HashSet};

use serde::Serialize;

use crate::mwe1::{
    unpack_ratio, Mwe1Slice, SepRow, FLAG_BASIC_MOTION, FLAG_BLOCKED, FLAG_FAST_PATH,
    FLAG_REFL_SEP, NO_ENTRY, NO_TOKEN, SLOT_GAP, SLOT_POSS, SLOT_REFL, TIERS,
    TIER_PRIORITY_BY_CODE,
};
use crate::unicode_norm::{norm_word, SurfaceToken};

const CLAUSE_BREAK_CHARS: [char; 16] = [
    ',', ';', ':', '.', '!', '?', '(', ')', '\u{2014}', '\u{2013}', '"', '\u{00AB}', '\u{00BB}',
    '\u{201C}', '\u{201D}', '\u{201E}',
];

#[inline]
fn is_clause_break_char(c: char) -> bool {
    c == '\u{201F}' || CLAUSE_BREAK_CHARS.contains(&c)
}

const POSS_TOKENS: [&str; 8] = ["my", "your", "his", "her", "its", "our", "their", "thy"];
const REFL_EN_TOKENS: [&str; 8] = [
    "myself",
    "yourself",
    "himself",
    "herself",
    "itself",
    "ourselves",
    "yourselves",
    "themselves",
];
const ROMANCE_APOSTROPHE_PREFIXES: [&str; 8] = [
    "l'", "s'", "m'", "t'", "l\u{2019}", "s\u{2019}", "m\u{2019}", "t\u{2019}",
];

fn refl_tokens_for(lang: &str) -> &'static [&'static str] {
    match lang {
        "de" => &["sich", "mich", "dich", "uns", "euch"],
        "nl" => &["zich", "me", "je", "ons", "jullie", "mezelf", "jezelf", "zichzelf", "onszelf"],
        "sv" => &["sig", "mig", "dig", "oss", "er"],
        "es" => &["me", "te", "se", "nos", "os"],
        "ca" => &["em", "et", "es", "ens", "us", "me", "te", "se"],
        "fr" => &["me", "te", "se", "nous", "vous", "m", "t", "s"],
        "it" => &["mi", "ti", "si", "ci", "vi"],
        "pt" => &["me", "te", "se", "nos", "vos"],
        "pl" => &["si\u{0119}", "sobie"],
        _ => &[],
    }
}

fn enclitic_suffixes_for(lang: &str) -> &'static [&'static str] {
    match lang {
        "es" => &["me", "te", "se", "nos", "os", "lo", "la", "le"],
        "ca" => &["-se", "-me", "-te", "-nos", "-vos", "-lo", "-la", "-ho", "-hi", "-en"],
        "it" => &["si", "mi", "ti", "ci", "vi"],
        "pt" => &["-se", "-me", "-te", "-nos", "-vos", "-lo", "-la", "-los", "-las", "-lhe", "-lhes"],
        _ => &[],
    }
}

fn allomorphs_for(lang: &str, norm: &str) -> Option<&'static [&'static str]> {
    match lang {
        "uk" => match norm {
            "в" => Some(&["в", "у"]),
            "у" => Some(&["у", "в"]),
            "з" => Some(&["з", "із", "зі"]),
            "із" => Some(&["із", "з", "зі"]),
            "зі" => Some(&["зі", "з", "із"]),
            _ => None,
        },
        "ru" => match norm {
            "в" => Some(&["в", "во"]),
            "во" => Some(&["во", "в"]),
            "с" => Some(&["с", "со"]),
            "со" => Some(&["со", "с"]),
            "к" => Some(&["к", "ко"]),
            "ко" => Some(&["ко", "к"]),
            "о" => Some(&["о", "об", "обо"]),
            "об" => Some(&["об", "о", "обо"]),
            "обо" => Some(&["обо", "о", "об"]),
            "из" => Some(&["из", "изо"]),
            "изо" => Some(&["изо", "из"]),
            "от" => Some(&["от", "ото"]),
            "ото" => Some(&["ото", "от"]),
            "под" => Some(&["под", "подо"]),
            "подо" => Some(&["подо", "под"]),
            "над" => Some(&["над", "надо"]),
            "надо" => Some(&["надо", "над"]),
            "перед" => Some(&["перед", "передо"]),
            "передо" => Some(&["передо", "перед"]),
            _ => None,
        },
        "pl" => match norm {
            "w" => Some(&["w", "we"]),
            "we" => Some(&["we", "w"]),
            "z" => Some(&["z", "ze"]),
            "ze" => Some(&["ze", "z"]),
            "od" => Some(&["od", "ode"]),
            "ode" => Some(&["ode", "od"]),
            "pod" => Some(&["pod", "pode"]),
            "pode" => Some(&["pode", "pod"]),
            "przed" => Some(&["przed", "przede"]),
            "przede" => Some(&["przede", "przed"]),
            "nad" => Some(&["nad", "nade"]),
            "nade" => Some(&["nade", "nad"]),
            "bez" => Some(&["bez", "beze"]),
            "beze" => Some(&["beze", "bez"]),
            _ => None,
        },
        _ => None,
    }
}

fn uk_regular_verb_fallback(word: &str) -> Vec<String> {
    let char_len = word.chars().count();
    if char_len < 5 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for suf in ["лася", "лося", "лися", "ється", "ються", "яться", "аться"] {
        if let Some(stem) = word.strip_suffix(suf) {
            if stem.chars().count() > 2 {
                if suf.starts_with('л') {
                    out.push(format!("{stem}тися"));
                    out.push(format!("{stem}ти"));
                } else {
                    out.push(format!("{stem}атися"));
                    out.push(format!("{stem}итися"));
                    out.push(format!("{stem}ити"));
                    out.push(format!("{stem}ати"));
                }
                return out;
            }
        }
    }
    for suf in ["ла", "ло", "ли"] {
        if let Some(stem) = word.strip_suffix(suf) {
            if stem.chars().count() > 2 {
                out.push(format!("{stem}ти"));
                return out;
            }
        }
    }
    if word.ends_with('в') && char_len >= 6 {
        let mut chars = word.chars();
        chars.next_back();
        out.push(format!("{}ти", chars.as_str()));
    }
    out
}

fn format_phrase(words_by_id: &HashMap<i32, &str>, token_ids: &[i32]) -> (String, bool) {
    let mut runs: Vec<Vec<&str>> = Vec::new();
    let mut cur: Vec<&str> = Vec::new();
    let mut prev_id: Option<i32> = None;
    for &tid in token_ids {
        let Some(&w) = words_by_id.get(&tid) else {
            continue;
        };
        if w.is_empty() {
            continue;
        }
        if prev_id.map_or(true, |p| tid == p + 1) {
            cur.push(w);
        } else {
            runs.push(std::mem::take(&mut cur));
            cur.push(w);
        }
        prev_id = Some(tid);
    }
    if !cur.is_empty() {
        runs.push(cur);
    }
    let text = runs
        .iter()
        .map(|r| r.join(" "))
        .collect::<Vec<_>>()
        .join(" \u{2026} ");
    (text, runs.len() > 1)
}

#[derive(Debug, Clone, Serialize)]
pub struct Stage1Hit {
    pub token_ids: Vec<i32>,
    pub phrase: String,
    pub is_disc: bool,
    pub tier: String,
    pub canonical: String,
    pub is_clause_final: bool,
    pub idiom_ratio: f64,
    pub is_basic_motion: bool,
    pub is_slot_or_refl: bool,
    pub is_fast_path: bool,
    pub is_blocked: bool,
}

struct WordItem {
    full_idx: usize,
    tid: i32,
    norm: String,
    cids: Vec<u32>,
    keyset: HashSet<u32>,
}

pub struct Stage1Matcher {
    lang: String,
    sl: Mwe1Slice,
    max_len: usize,
}

impl Stage1Matcher {
    pub fn open(lang: &str, mwe1_bytes: &[u8]) -> Result<Self, String> {
        let sl = Mwe1Slice::open_lang(mwe1_bytes, lang)?;
        Ok(Self {
            lang: lang.to_string(),
            sl,
            max_len: 6,
        })
    }

    pub fn open_file(lang: &str, path: &std::path::Path) -> Result<Self, String> {
        let sl = Mwe1Slice::open_lang_file(path, lang)?;
        Ok(Self {
            lang: lang.to_string(),
            sl,
            max_len: 6,
        })
    }

    fn add_unique(out: &mut Vec<u32>, seen: &mut HashSet<u32>, wid: i32) {
        if wid >= 0 {
            let u = wid as u32;
            if seen.insert(u) {
                out.push(u);
            }
        }
    }

    pub fn candidate_ids(&self, surface_norm: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        if let Some(alts) = allomorphs_for(&self.lang, surface_norm) {
            for &alt in alts {
                Self::add_unique(&mut out, &mut seen, self.sl.find_string_id(alt));
            }
            return out;
        }

        let surf_id = self.sl.find_string_id(surface_norm);
        let lems = if surf_id >= 0 {
            self.sl.get_lemmas(surf_id as u32)
        } else {
            Vec::new()
        };
        if lems.is_empty() {
            Self::add_unique(&mut out, &mut seen, surf_id);
            if self.lang == "uk" {
                for alt in uk_regular_verb_fallback(surface_norm) {
                    Self::add_unique(&mut out, &mut seen, self.sl.find_string_id(&alt));
                }
            }
        } else if surf_id >= 0 && lems.contains(&(surf_id as u32)) {
            for lid in lems {
                Self::add_unique(&mut out, &mut seen, lid as i32);
            }
        } else {
            Self::add_unique(&mut out, &mut seen, surf_id);
            for lid in lems {
                Self::add_unique(&mut out, &mut seen, lid as i32);
            }
        }

        if self.lang == "ru" && surface_norm.contains('ё') {
            let alt = surface_norm.replace('ё', "е");
            let alt_id = self.sl.find_string_id(&alt);
            Self::add_unique(&mut out, &mut seen, alt_id);
            if alt_id >= 0 {
                for lid in self.sl.get_lemmas(alt_id as u32) {
                    Self::add_unique(&mut out, &mut seen, lid as i32);
                }
            }
        }

        if matches!(self.lang.as_str(), "fr" | "ca" | "it") {
            for pref in ROMANCE_APOSTROPHE_PREFIXES {
                if let Some(tail) = surface_norm.strip_prefix(pref) {
                    if tail.chars().count() > 1 {
                        let tail_id = self.sl.find_string_id(tail);
                        Self::add_unique(&mut out, &mut seen, tail_id);
                        if tail_id >= 0 {
                            for lid in self.sl.get_lemmas(tail_id as u32) {
                                Self::add_unique(&mut out, &mut seen, lid as i32);
                            }
                        }
                        break;
                    }
                }
            }
        }

        let sufs = enclitic_suffixes_for(&self.lang);
        if !sufs.is_empty() {
            for &suf in sufs {
                let is_hyphen = suf.starts_with('-');
                let min_base = if is_hyphen { 2 } else { 3 };
                if let Some(base) = surface_norm.strip_suffix(suf) {
                    let base_chars = base.chars().count();
                    if base_chars >= min_base {
                        if is_hyphen {
                            let base_id = self.sl.find_string_id(base);
                            Self::add_unique(&mut out, &mut seen, base_id);
                            if base_id >= 0 {
                                for lid in self.sl.get_lemmas(base_id as u32) {
                                    Self::add_unique(&mut out, &mut seen, lid as i32);
                                }
                            }
                            break;
                        }
                        if self.lang == "es"
                            && (base.ends_with("ando")
                                || base.ends_with("iendo")
                                || base.ends_with("ándo")
                                || base.ends_with("iéndo"))
                        {
                            let es_base = base.replace("ándo", "ando").replace("iéndo", "iendo");
                            let base_id = self.sl.find_string_id(&es_base);
                            Self::add_unique(&mut out, &mut seen, base_id);
                            if base_id >= 0 {
                                for lid in self.sl.get_lemmas(base_id as u32) {
                                    Self::add_unique(&mut out, &mut seen, lid as i32);
                                }
                            }
                            break;
                        }
                        if (self.lang == "it" && base_chars >= 3)
                            || base.ends_with("ar")
                            || base.ends_with("er")
                            || base.ends_with("ir")
                            || base.ends_with("re")
                        {
                            if self.lang == "it" && !base.ends_with('e') {
                                let with_e = format!("{base}e");
                                Self::add_unique(&mut out, &mut seen, self.sl.find_string_id(&with_e));
                            } else {
                                Self::add_unique(&mut out, &mut seen, self.sl.find_string_id(base));
                            }
                            let base_id = self.sl.find_string_id(base);
                            if base_id >= 0 {
                                for lid in self.sl.get_lemmas(base_id as u32) {
                                    Self::add_unique(&mut out, &mut seen, lid as i32);
                                }
                            }
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    pub fn match_tokens(&self, tokens: &[SurfaceToken]) -> Vec<Stage1Hit> {
        let mut words_by_id: HashMap<i32, &str> = HashMap::new();
        let mut word_items: Vec<WordItem> = Vec::new();
        let mut clause_breaks = vec![false; tokens.len()];

        for (full_idx, t) in tokens.iter().enumerate() {
            if t.is_punct {
                if t.form.chars().any(is_clause_break_char) {
                    clause_breaks[full_idx] = true;
                }
                continue;
            }
            words_by_id.insert(t.id, t.form.as_str());
            let wn = norm_word(&t.form);
            let cids = self.candidate_ids(&wn);
            let keyset: HashSet<u32> = cids.iter().copied().collect();
            word_items.push(WordItem {
                full_idx,
                tid: t.id,
                norm: wn,
                cids,
                keyset,
            });
        }

        let has_break = |a: usize, b: usize| -> bool {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            for &brk in &clause_breaks[lo + 1..hi] {
                if brk {
                    return true;
                }
            }
            false
        };
        let is_cf = |full_idx: usize| -> bool {
            if full_idx + 1 >= tokens.len() {
                return true;
            }
            clause_breaks[full_idx + 1]
        };

        let found: std::cell::RefCell<BTreeMap<Vec<i32>, (u8, Stage1Hit)>> =
            std::cell::RefCell::new(BTreeMap::new());
        let found_order: std::cell::RefCell<Vec<Vec<i32>>> = std::cell::RefCell::new(Vec::new());
        let mut record = |tids: &[i32],
                          canon_id: u32,
                          flags: u8,
                          ratio_u16: u16,
                          is_disc: bool,
                          clause_final: bool,
                          is_slot_or_refl: bool,
                          allow_fast_path: bool,
                          allow_basic_motion: bool| {
            let mut key = tids.to_vec();
            key.sort_unstable();
            let tcode = (flags & 0x0F) as usize;
            let prio = TIER_PRIORITY_BY_CODE[tcode];
            let ratio = unpack_ratio(ratio_u16);
            let mut found_mut = found.borrow_mut();
            let (is_new, replace) = match found_mut.get(&key) {
                None => (true, true),
                Some((prev_prio, prev_hit)) => (
                    false,
                    prio > *prev_prio || (prio == *prev_prio && ratio > prev_hit.idiom_ratio),
                ),
            };
            if replace {
                let (phrase, disc) = format_phrase(&words_by_id, &key);
                let hit = Stage1Hit {
                    token_ids: key.clone(),
                    phrase,
                    is_disc: disc || is_disc,
                    tier: TIERS[tcode].to_string(),
                    canonical: self.sl.get_string(canon_id),
                    is_clause_final: clause_final,
                    idiom_ratio: ratio,
                    is_basic_motion: allow_basic_motion && (flags & FLAG_BASIC_MOTION) != 0,
                    is_slot_or_refl,
                    is_fast_path: allow_fast_path && !(disc || is_disc) && (flags & FLAG_FAST_PATH) != 0,
                    is_blocked: (flags & FLAG_BLOCKED) != 0,
                };
                if is_new {
                    found_order.borrow_mut().push(key.clone());
                }
                found_mut.insert(key, (prio, hit));
            }
        };

        let n_words = word_items.len();

        // 1) Contiguous trie
        for sw in 0..n_words {
            let mut active = Vec::new();
            let mut seen_n = HashSet::new();
            for &wid in &word_items[sw].cids {
                let nxt = self.sl.trie_step(0, wid);
                if nxt >= 0 && seen_n.insert(nxt as usize) {
                    active.push(nxt as usize);
                }
            }
            if active.is_empty() {
                continue;
            }
            let mut cur_tids = vec![word_items[sw].tid];
            let mut prev_full = word_items[sw].full_idx;
            for step in 1..self.max_len {
                let pw = sw + step;
                if pw >= n_words {
                    break;
                }
                let full_p = word_items[pw].full_idx;
                if has_break(prev_full, full_p) {
                    break;
                }
                let mut next_active = Vec::new();
                let mut seen_na = HashSet::new();
                for &node in &active {
                    for &wid in &word_items[pw].cids {
                        let nxt = self.sl.trie_step(node, wid);
                        if nxt >= 0 && seen_na.insert(nxt as usize) {
                            next_active.push(nxt as usize);
                        }
                    }
                }
                if next_active.is_empty() {
                    break;
                }
                cur_tids.push(word_items[pw].tid);
                prev_full = full_p;
                let mut best_idx = NO_ENTRY;
                let mut best_prio: i32 = -1;
                for &node in &next_active {
                    let (_, _, eidx) = self.sl.trie_node(node);
                    if eidx != NO_ENTRY {
                        let (_, eflags, _) = self.sl.contig_entry(eidx as usize);
                        let p = TIER_PRIORITY_BY_CODE[(eflags & 0x0F) as usize] as i32;
                        if best_idx == NO_ENTRY || p > best_prio {
                            best_idx = eidx;
                            best_prio = p;
                        }
                    }
                }
                if best_idx != NO_ENTRY {
                    let (cid, eflags, eratio) = self.sl.contig_entry(best_idx as usize);
                    record(
                        &cur_tids,
                        cid,
                        eflags as u8,
                        eratio,
                        false,
                        is_cf(full_p),
                        false,
                        true,
                        true,
                    );
                }
                active = next_active;
            }
        }

        // 2) Slot templates (English)
        if self.sl.slot_count > 0 {
            for sw in 0..n_words {
                let mut cands = Vec::new();
                for &wid in &word_items[sw].cids {
                    cands.extend(self.sl.slots_for_head(wid));
                }
                for row in cands {
                    let pat = self.sl.slot_pattern(row.tok_start, row.tok_len);
                    let mut matched = Vec::new();
                    self.match_slot_pat(
                        &word_items,
                        &has_break,
                        &is_cf,
                        sw,
                        0,
                        &pat,
                        &mut matched,
                        None,
                        row.canon_id,
                        row.flags,
                        row.ratio_u16,
                        &mut record,
                    );
                }
            }
        }

        // 3) Separable / particle verb frames
        if self.sl.sep_count > 0 {
            let sep_refl = matches!(self.lang.as_str(), "de" | "nl");
            let refl_set = refl_tokens_for(&self.lang);
            for i in 0..n_words {
                let full_i = word_items[i].full_idx;
                let tid_i = word_items[i].tid;
                let mut by_part: HashMap<u32, SepRow> = HashMap::new();
                for &wid in &word_items[i].cids {
                    for row in self.sl.sep_for_verb(wid) {
                        match by_part.get(&row.part_id) {
                            Some(prev) if prev.max_gap >= row.max_gap => {}
                            _ => {
                                by_part.insert(row.part_id, row);
                            }
                        }
                    }
                }
                if by_part.is_empty() {
                    continue;
                }
                let max_g = by_part.values().map(|r| r.max_gap as usize).max().unwrap_or(0);
                let end = (i + max_g + 2).min(n_words);
                for j in (i + 1)..end {
                    let full_j = word_items[j].full_idx;
                    if has_break(full_i, full_j) {
                        break;
                    }
                    let p_id = self.sl.find_string_id(&word_items[j].norm);
                    if p_id < 0 {
                        continue;
                    }
                    let Some(&hit) = by_part.get(&(p_id as u32)) else {
                        continue;
                    };
                    if (j - i - 1) > hit.max_gap as usize {
                        continue;
                    }
                    let tid_j = word_items[j].tid;
                    let cf = is_cf(full_j);
                    let mut pair_key = vec![tid_i, tid_j];
                    pair_key.sort_unstable();
                    if (j - i - 1) > 0 || !found.borrow().contains_key(&pair_key) {
                        record(
                            &[tid_i, tid_j],
                            hit.canon_id,
                            hit.flags,
                            hit.ratio_u16,
                            j - i - 1 > 0,
                            cf,
                            false,
                            false,
                            true,
                        );
                    }
                    if sep_refl && (hit.flags & FLAG_REFL_SEP) != 0 {
                        for r_item in &word_items[(i + 1)..j] {
                            if refl_set.contains(&r_item.norm.as_str()) {
                                record(
                                    &[tid_i, r_item.tid, tid_j],
                                    hit.canon_id,
                                    hit.flags,
                                    hit.ratio_u16,
                                    true,
                                    cf,
                                    true,
                                    false,
                                    true,
                                );
                                break;
                            }
                        }
                    }
                }
            }
        }

        // 4) Reflexive verb frames
        let refl_tokens = refl_tokens_for(&self.lang);
        if !refl_tokens.is_empty() && self.sl.refl_count > 0 {
            for i in 0..n_words {
                let mut refl_entry = None;
                for &wid in &word_items[i].cids {
                    if let Some(r) = self.sl.refl_for_verb(wid) {
                        refl_entry = Some(r);
                        break;
                    }
                }
                let Some(entry) = refl_entry else {
                    continue;
                };
                let full_i = word_items[i].full_idx;
                let tid_i = word_items[i].tid;
                let fwd_end = (i + 7).min(n_words);
                for j in (i + 1)..fwd_end {
                    let full_j = word_items[j].full_idx;
                    if has_break(full_i, full_j) {
                        break;
                    }
                    if refl_tokens.contains(&word_items[j].norm.as_str()) {
                        record(
                            &[tid_i, word_items[j].tid],
                            entry.canon_id,
                            entry.flags,
                            entry.ratio_u16,
                            j - i - 1 > 0,
                            is_cf(full_j),
                            true,
                            false,
                            false,
                        );
                        break;
                    }
                }
                let bwd_start = i.saturating_sub(6);
                for j in (bwd_start..i).rev() {
                    let full_j = word_items[j].full_idx;
                    if has_break(full_j, full_i) {
                        break;
                    }
                    if refl_tokens.contains(&word_items[j].norm.as_str()) {
                        record(
                            &[word_items[j].tid, tid_i],
                            entry.canon_id,
                            entry.flags,
                            entry.ratio_u16,
                            i - j - 1 > 0,
                            is_cf(full_i),
                            true,
                            false,
                            false,
                        );
                        break;
                    }
                }
            }
        }

        // 5) Flexible 2-3 token frames
        if self.sl.flex_count > 0 {
            let mut allo_cache: HashMap<u32, HashSet<u32>> = HashMap::new();
            let mut expand_allo = |tok_id: u32| -> HashSet<u32> {
                if let Some(cached) = allo_cache.get(&tok_id) {
                    return cached.clone();
                }
                let s = self.sl.get_string(tok_id);
                let mut set = HashSet::new();
                if let Some(alts) = allomorphs_for(&self.lang, &s) {
                    for &a in alts {
                        let aid = self.sl.find_string_id(a);
                        if aid >= 0 {
                            set.insert(aid as u32);
                        }
                    }
                } else {
                    set.insert(tok_id);
                }
                allo_cache.insert(tok_id, set.clone());
                set
            };

            for i in 0..n_words {
                let full_i = word_items[i].full_idx;
                let tid_i = word_items[i].tid;
                let mut f_cands = Vec::new();
                for &wid in &word_items[i].cids {
                    f_cands.extend(self.sl.flex_for_head(wid));
                }
                for row in f_cands {
                    let mg = row.max_gap as usize;
                    if row.tok2 == NO_TOKEN {
                        let t_keys = expand_allo(row.tok1);
                        let end = (i + mg + 2).min(n_words);
                        for j in (i + 1)..end {
                            let full_j = word_items[j].full_idx;
                            if has_break(full_i, full_j) {
                                break;
                            }
                            if !word_items[j].keyset.is_disjoint(&t_keys) {
                                record(
                                    &[tid_i, word_items[j].tid],
                                    row.canon_id,
                                    row.flags,
                                    row.ratio_u16,
                                    j - i - 1 > 0,
                                    is_cf(full_j),
                                    false,
                                    false,
                                    false,
                                );
                                break;
                            }
                        }
                    } else {
                        let t1_k = expand_allo(row.tok1);
                        let t2_k = expand_allo(row.tok2);
                        let end_j = (i + mg + 2).min(n_words);
                        for j in (i + 1)..end_j {
                            let full_j = word_items[j].full_idx;
                            if has_break(full_i, full_j) {
                                break;
                            }
                            if !word_items[j].keyset.is_disjoint(&t1_k) {
                                let end_k = (j + mg + 2).min(n_words);
                                for k in (j + 1)..end_k {
                                    let full_k = word_items[k].full_idx;
                                    if has_break(full_j, full_k) {
                                        break;
                                    }
                                    if !word_items[k].keyset.is_disjoint(&t2_k) {
                                        record(
                                            &[tid_i, word_items[j].tid, word_items[k].tid],
                                            row.canon_id,
                                            row.flags,
                                            row.ratio_u16,
                                            (j - i - 1 > 0) || (k - j - 1 > 0),
                                            is_cf(full_k),
                                            false,
                                            false,
                                            false,
                                        );
                                        break;
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }

        let mut found_map = found.into_inner();
        found_order
            .into_inner()
            .into_iter()
            .filter_map(|k| found_map.remove(&k).map(|(_, h)| h))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn match_slot_pat(
        &self,
        word_items: &[WordItem],
        has_break: &dyn Fn(usize, usize) -> bool,
        is_cf: &dyn Fn(usize) -> bool,
        wi: usize,
        pi: usize,
        pat: &[u32],
        matched: &mut Vec<i32>,
        last_full: Option<usize>,
        canon_id: u32,
        flags: u8,
        ratio_u16: u16,
        record: &mut dyn FnMut(&[i32], u32, u8, u16, bool, bool, bool, bool, bool),
    ) {
        if pi == pat.len() {
            let is_d = matched.len() >= 2
                && matched
                    .windows(2)
                    .any(|w| w[1] != w[0] + 1);
            let cf = last_full.map(is_cf).unwrap_or(true);
            record(matched, canon_id, flags, ratio_u16, is_d, cf, true, false, false);
            return;
        }
        if wi >= word_items.len() {
            return;
        }
        let item = &word_items[wi];
        if let Some(lf) = last_full {
            if has_break(lf, item.full_idx) {
                return;
            }
        }
        let tok = pat[pi];
        if tok == SLOT_POSS {
            if POSS_TOKENS.contains(&item.norm.as_str()) {
                matched.push(item.tid);
                self.match_slot_pat(
                    word_items,
                    has_break,
                    is_cf,
                    wi + 1,
                    pi + 1,
                    pat,
                    matched,
                    Some(item.full_idx),
                    canon_id,
                    flags,
                    ratio_u16,
                    record,
                );
                matched.pop();
            }
        } else if tok == SLOT_REFL {
            if REFL_EN_TOKENS.contains(&item.norm.as_str()) {
                matched.push(item.tid);
                self.match_slot_pat(
                    word_items,
                    has_break,
                    is_cf,
                    wi + 1,
                    pi + 1,
                    pat,
                    matched,
                    Some(item.full_idx),
                    canon_id,
                    flags,
                    ratio_u16,
                    record,
                );
                matched.pop();
            }
        } else if tok == SLOT_GAP {
            for skip in 1..=3 {
                let nw = wi + skip;
                if nw >= word_items.len() {
                    break;
                }
                if let Some(lf) = last_full {
                    if has_break(lf, word_items[nw].full_idx) {
                        break;
                    }
                }
                self.match_slot_pat(
                    word_items,
                    has_break,
                    is_cf,
                    nw,
                    pi + 1,
                    pat,
                    matched,
                    last_full,
                    canon_id,
                    flags,
                    ratio_u16,
                    record,
                );
            }
        } else if item.keyset.contains(&tok) {
            matched.push(item.tid);
            self.match_slot_pat(
                word_items,
                has_break,
                is_cf,
                wi + 1,
                pi + 1,
                pat,
                matched,
                Some(item.full_idx),
                canon_id,
                flags,
                ratio_u16,
                record,
            );
            matched.pop();
        }
    }
}
