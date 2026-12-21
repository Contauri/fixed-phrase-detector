import { createHash } from 'node:crypto';

const TOKEN_RE = /\p{L}+(?:[·'’-]\p{L}+)*|\p{N}+(?:[.,:/-]\p{N}+)*|[^\s\p{L}\p{N}]/gu;
const WORD_CHAR_RE = /[\p{L}\p{N}]/u;

export function tokenizeSurface(text) {
  const tokens = [];
  const src = String(text || '');
  let id = 1;
  for (const match of src.matchAll(TOKEN_RE)) {
    const form = match[0];
    tokens.push({
      id: id++,
      form,
      isPunct: !WORD_CHAR_RE.test(form),
    });
  }
  return tokens;
}

export function normWord(w) {
  return String(w || '')
    .toLowerCase()
    .replaceAll(/[’‘]/g, "'")
    .replace(/^[^\p{L}\p{N}']+|[^\p{L}\p{N}']+$/gu, '')
    .trim();
}

export function normSentenceText(text) {
  return String(text || '')
    .normalize('NFKC')
    .toLowerCase()
    .replaceAll(/[’‘]/g, "'")
    .replaceAll(/[^\p{L}\p{N}' ]+/gu, ' ')
    .replaceAll(/\s+/g, ' ')
    .trim();
}

export function sentenceHash(text) {
  return createHash('sha256').update(normSentenceText(text)).digest('hex');
}

export function fiveGramSignatures(tokens) {
  const words = tokens
    .filter((t) => !t.isPunct)
    .map((t) => normWord(t.form))
    .filter(Boolean);
  const sigs = new Set();
  if (words.length < 5) return sigs;
  for (let i = 0; i <= words.length - 5; i++) {
    sigs.add(words.slice(i, i + 5).join(' '));
  }
  return sigs;
}

export function filterAgainstEval(candidates, evalHashes, evalNgrams) {
  const kept = [];
  let droppedExact = 0;
  let droppedNgram = 0;
  for (const item of candidates) {
    const h = item.hash ?? sentenceHash(item.text);
    if (evalHashes.has(h)) {
      droppedExact++;
      continue;
    }
    const toks = item.tokens ?? tokenizeSurface(item.text);
    const sigs = fiveGramSignatures(toks);
    let leaked = false;
    for (const s of sigs) {
      if (evalNgrams.has(s)) {
        leaked = true;
        break;
      }
    }
    if (leaked) {
      droppedNgram++;
      continue;
    }
    kept.push(item);
  }
  return { kept, droppedExact, droppedNgram };
}

function expandVirtualTokens(tokens) {
  const virtual = [];
  let vPos = 0;
  for (const t of tokens) {
    if (t.isPunct) continue;
    const norm = normWord(t.form);
    if (!norm) continue;
    // Match the full surface token first (for unsplit words like "s'agit" or "l'Agència").
    virtual.push({ id: t.id, vPos: vPos++, norm });
    // Also expose apostrophe-split subparts mapped to the parent surface token ID so
    // model outputs like ["s'", "agit", "de"] or ["Agència", "Tributària"] align cleanly.
    const apoIdx = norm.indexOf("'");
    if (apoIdx > 0 && apoIdx < norm.length - 1) {
      const prefixWithApo = norm.slice(0, apoIdx + 1);
      const stem = norm.slice(apoIdx + 1);
      virtual.push({ id: t.id, vPos: vPos++, norm: prefixWithApo });
      // For nested apostrophes (rare), keep the remaining tail as one stem and also split parts.
      const subParts = stem.split("'").filter(Boolean);
      if (subParts.length === 1) {
        virtual.push({ id: t.id, vPos: vPos++, norm: stem });
      } else {
        for (let s = 0; s < subParts.length; s++) {
          const piece = s < subParts.length - 1 ? `${subParts[s]}'` : subParts[s];
          virtual.push({ id: t.id, vPos: vPos++, norm: piece });
        }
      }
    }
  }
  return virtual;
}

export function alignWordsToTokenIds(rawWords, tokens) {
  if (!Array.isArray(rawWords) || rawWords.length === 0) return null;
  const target = [];
  for (const w of rawWords) {
    const parts = String(w || '')
      .trim()
      .split(/\s+/)
      .filter(Boolean);
    for (const p of parts) {
      const n = normWord(p);
      if (n) target.push(n);
    }
  }
  if (target.length < 2) return null;

  const virtual = expandVirtualTokens(tokens);
  const matchPos = target.map((tw) => {
    const hits = [];
    for (const vt of virtual) {
      if (vt.norm === tw) hits.push(vt.vPos);
    }
    return hits;
  });
  if (matchPos.some((h) => h.length === 0)) return null;

  // Map surface token ID to its sentence word order so we can minimize surface span.
  const surfOrder = new Map();
  let orderIdx = 0;
  for (const t of tokens) {
    if (!t.isPunct) surfOrder.set(t.id, orderIdx++);
  }

  let best = null;
  let bestSpan = Infinity;
  let explored = 0;

  const dfs = (k, prevVPos, chosen) => {
    if (explored > 2000) return;
    if (k === matchPos.length) {
      const uniqueIds = new Set(chosen.map((vp) => virtual[vp].id));
      if (uniqueIds.size < 2) return;
      explored++;
      const firstOrd = surfOrder.get(virtual[chosen[0]].id) ?? 0;
      const lastOrd = surfOrder.get(virtual[chosen[chosen.length - 1]].id) ?? 0;
      const span = lastOrd - firstOrd;
      if (span < bestSpan) {
        bestSpan = span;
        best = [...chosen];
      }
      return;
    }
    for (const vp of matchPos[k]) {
      if (vp <= prevVPos) continue;
      if (bestSpan !== Infinity && chosen.length > 0) {
        const firstOrd = surfOrder.get(virtual[chosen[0]].id) ?? 0;
        const curOrd = surfOrder.get(virtual[vp].id) ?? 0;
        if (curOrd - firstOrd >= bestSpan) break;
      }
      chosen.push(vp);
      dfs(k + 1, vp, chosen);
      chosen.pop();
    }
  };
  dfs(0, -1, []);

  if (!best) return null;
  const ids = [];
  const seenId = new Set();
  for (const vp of best) {
    const id = virtual[vp].id;
    if (!seenId.has(id)) {
      seenId.add(id);
      ids.push(id);
    }
  }
  if (ids.length < 2) return null;
  const tokenMap = new Map(tokens.map((t) => [t.id, t.form]));
  const text = ids.map((id) => tokenMap.get(id) || '').join(' ');
  const isDiscontinuous = ids[ids.length - 1] - ids[0] + 1 > ids.length;
  return { tokens: ids, text, isDiscontinuous };
}

function extractJsonText(raw) {
  const trimmed = String(raw || '').trim();
  if (!trimmed) return '';
  if (trimmed.startsWith('{')) return trimmed;
  const fence = /```(?:json)?\s*([\s\S]*?)```/i.exec(trimmed);
  if (fence) return fence[1].trim();
  const first = trimmed.indexOf('{');
  const last = trimmed.lastIndexOf('}');
  if (first >= 0 && last > first) return trimmed.slice(first, last + 1);
  return trimmed;
}

export function validateAndAlign(rawContent, sent, allowedTypes) {
  let parsed;
  try {
    parsed = JSON.parse(extractJsonText(rawContent));
  } catch (err) {
    return {
      valid: false,
      parseError: err instanceof Error ? err.message : String(err),
      phrases: [],
      alignFailures: 0,
      invalidEntries: 0,
    };
  }
  const rawPhrases = Array.isArray(parsed?.phrases) ? parsed.phrases : null;
  if (!rawPhrases) {
    return {
      valid: false,
      parseError: 'missing phrases array',
      phrases: [],
      alignFailures: 0,
      invalidEntries: 1,
    };
  }

  const phrases = [];
  const seen = new Set();
  let alignFailures = 0;
  let invalidEntries = 0;

  for (const p of rawPhrases) {
    if (!p || !Array.isArray(p.words) || !allowedTypes.includes(p.type)) {
      invalidEntries++;
      continue;
    }
    const aligned = alignWordsToTokenIds(p.words, sent.tokens);
    if (!aligned) {
      alignFailures++;
      continue;
    }
    const key = aligned.tokens.join(',');
    if (seen.has(key)) continue;
    seen.add(key);
    phrases.push({ ...aligned, type: p.type, rawWords: p.words });
  }
  return { valid: true, parseError: null, phrases, alignFailures, invalidEntries };
}
