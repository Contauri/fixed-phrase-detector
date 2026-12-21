#!/usr/bin/env node
// Labels mined v4 real-book sentences with Claude Sonnet (via local `claude -p`), caching every
// batch immediately for resumability, without showing v3 predictions to avoid anchoring bias.
//
// Usage:
//   node tool/label-v4-sonnet.mjs --artifacts-dir <dir> [--model sonnet] [--batch 20] [--langs en,es,...]
//   node tool/label-v4-sonnet.mjs --artifacts-dir <dir> --merge-only

import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { alignWordsToTokenIds, sentenceHash, tokenizeSurface } from '../src/align.mjs';
import { APP_LANGUAGES } from '../src/languages.mjs';

const VALID_TYPES = new Set(['idiom', 'phrasal', 'collocation', 'reflexive_idiom']);

function parseArgs(argv) {
  const args = {
    artifactsDir: '',
    model: 'sonnet',
    batch: 20,
    langs: [...APP_LANGUAGES],
    mergeOnly: false,
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--artifacts-dir' && argv[i + 1]) args.artifactsDir = path.resolve(argv[++i]);
    else if (argv[i] === '--model' && argv[i + 1]) args.model = argv[++i];
    else if (argv[i] === '--batch' && argv[i + 1]) args.batch = Number(argv[++i]);
    else if (argv[i] === '--langs' && argv[i + 1]) args.langs = argv[++i].split(',').map((s) => s.trim());
    else if (argv[i] === '--merge-only') args.mergeOnly = true;
  }
  if (!args.artifactsDir) throw new Error('Missing --artifacts-dir <dir>');
  return args;
}

function buildPrompt(lang, batch) {
  const lines = batch.map((s, idx) => `${idx + 1}. id="${s.id}" | text="${s.text.replaceAll('"', '\\"')}"`);
  return [
    `You are an expert linguist labelling fixed multiword expressions (MWEs) for an A2-B2 language learner reading books in language "${lang}".`,
    'Label every sentence independently from scratch. Return ONLY a JSON array (no prose, no markdown fences, no double quotes inside words or notes) with one object per input sentence:',
    '[{"id":"...","phrases":[{"words":["exact","surface","words"],"type":"idiom"|"phrasal"|"collocation"|"reflexive_idiom"}],"names":[["Proper","Name"]]}]',
    '',
    'Rules:',
    '1. Copy exact surface words verbatim from `text` in sentence order. For discontinuous spans, list only the expression words (skip intervening words).',
    '2. DO include: idioms, non-compositional phrasal or separable verbs (e.g. "worn out", "given up", "ruft ... an"), lexicalized/idiomatic reflexives (e.g. "darse cuenta", "se rendre compte", "accorgersi", "dra sig tillbaka"), fixed prepositional/adverbial connectors (e.g. "en cambio", "sobre todo", "in spite of", "till och med", "в скором времени"), and light-verb constructions (e.g. "take part", "принял участие", "maakt een eind aan").',
    '3. DO NOT include plain compositional reflexives (e.g. "se levantó", "se dirigió", "se hallará", "es sentiren", "si avvicinavano", "si ripose", "skończył się", "s\'approcha").',
    '4. DO NOT include ordinary compositional verb+preposition or verb+object pairs (e.g. "looked at", "waiting for", "sat down", "went out", "replied to", "зависит от", "отказывается от", "hört om", "se på", "confiava na", "sem merito", "Голосуйте за").',
    '5. COMPLETE spans only: always include required particles, articles, reflexives, negations, and prepositions (e.g. "ein Ende nehmen", "mir ... zumute ist", "nicht im geringsten", "lid ... van", "uit ... komen op", "ne ... fit que", "пришли в упадок", "не маю рації", "letade rätt på", "höll på att").',
    '6. NEVER merge two separate expressions in the same sentence into one entry; output them as two separate objects in `phrases`.',
    '7. Put proper names (people, places, organizations, book titles) into `names` only; never attach a proper name to a fixed phrase.',
    '8. If a sentence has no fixed phrases or names, output {"id":"...","phrases":[],"names":[]}.',
    '',
    'Sentences:',
    ...lines,
  ].join('\n');
}

function extractJsonArray(text) {
  const cleaned = text.trim().replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '');
  const start = cleaned.indexOf('[');
  const end = cleaned.lastIndexOf(']');
  if (start < 0 || end <= start) throw new Error(`No JSON array in reply: ${cleaned.slice(0, 240)}`);
  try {
    return JSON.parse(cleaned.slice(start, end + 1));
  } catch (err) {
    let depth = 0;
    let inStr = false;
    let esc = false;
    for (let i = start; i < cleaned.length; i++) {
      const ch = cleaned[i];
      if (inStr) {
        if (esc) esc = false;
        else if (ch === '\\') esc = true;
        else if (ch === '"') inStr = false;
      } else if (ch === '"') {
        inStr = true;
      } else if (ch === '[') {
        depth++;
      } else if (ch === ']') {
        depth--;
        if (depth === 0) return JSON.parse(cleaned.slice(start, i + 1));
      }
    }
    throw err;
  }
}

function callClaude(model, prompt) {
  const out = execFileSync(
    'claude',
    ['-p', '--model', model, '--tools', '', '--no-session-persistence', '--output-format', 'json', prompt],
    { encoding: 'utf8', maxBuffer: 10 * 1024 * 1024, stdio: ['ignore', 'pipe', 'pipe'] },
  );
  const envelope = JSON.parse(out);
  if (envelope.is_error) {
    const msg = String(envelope.result || 'unknown claude error');
    const err = new Error(`claude error: ${msg}`);
    err.fatalClaude = true;
    throw err;
  }
  return extractJsonArray(String(envelope.result || ''));
}

function normalizePhraseList(rawItem) {
  const phrases = [];
  if (Array.isArray(rawItem?.phrases)) {
    for (const p of rawItem.phrases) {
      if (Array.isArray(p?.words) && p.words.length >= 2) {
        const type = VALID_TYPES.has(p.type) ? p.type : 'idiom';
        phrases.push({ words: p.words.map((w) => String(w)), type });
      }
    }
  }
  const names = [];
  if (Array.isArray(rawItem?.names)) {
    for (const n of rawItem.names) {
      if (Array.isArray(n) && n.length >= 1) names.push(n.map((w) => String(w)));
    }
  }
  return { phrases, names };
}

function alignEntry(row, cached) {
  const tokens = tokenizeSurface(row.text);
  const alignedPhrases = [];
  const seenKeys = new Set();
  let droppedSpans = 0;
  let totalCandidateSpans = 0;

  for (const p of cached.phrases || []) {
    totalCandidateSpans++;
    const aligned = alignWordsToTokenIds(p.words, tokens);
    const ids = aligned?.tokens;
    if (!ids || ids.length < 2 || ids.length > 8) {
      droppedSpans++;
      continue;
    }
    const sorted = [...new Set(ids)].sort((a, b) => a - b);
    if (sorted.length < 2 || sorted.length > 8) {
      droppedSpans++;
      continue;
    }
    const key = `p:${sorted.join(',')}`;
    if (seenKeys.has(key)) continue;
    seenKeys.add(key);
    const byId = new Map(tokens.map((t) => [t.id, t.form]));
    let isDisc = false;
    for (let i = 1; i < sorted.length; i++) {
      if (sorted[i] !== sorted[i - 1] + 1) isDisc = true;
    }
    alignedPhrases.push({
      tokens: sorted,
      text: sorted.map((id) => byId.get(id) || '').join(' '),
      type: p.type || 'idiom',
      isDiscontinuous: isDisc,
      votes: 3,
      voters: ['claude-sonnet-5'],
    });
  }

  let alignedNames = 0;
  for (const n of cached.names || []) {
    const aligned = alignWordsToTokenIds(n, tokens);
    const ids = aligned?.tokens;
    if (!ids || ids.length < 2 || ids.length > 8) continue;
    const sorted = [...new Set(ids)].sort((a, b) => a - b);
    if (sorted.length < 2 || sorted.length > 8) continue;
    const key = `n:${sorted.join(',')}`;
    if (seenKeys.has(key)) continue;
    seenKeys.add(key);
    const byId = new Map(tokens.map((t) => [t.id, t.form]));
    alignedPhrases.push({
      tokens: sorted,
      text: sorted.map((id) => byId.get(id) || '').join(' '),
      type: 'name',
      isDiscontinuous: false,
      votes: 3,
      voters: ['claude-sonnet-5'],
    });
    alignedNames++;
  }

  return {
    record: {
      id: row.id,
      lang: row.lang,
      source: row.source,
      bucket: row.bucket,
      text: row.text,
      hash: sentenceHash(row.text),
      tokens,
      mode: 'sonnet-v4',
      ranDeepseek: false,
      teachersCalled: ['claude-sonnet-5'],
      phrases: alignedPhrases,
      singleVotes: [],
      parseErrors: 0,
      alignFailures: droppedSpans,
    },
    stats: {
      totalCandidateSpans,
      droppedSpans,
      alignedFixed: alignedPhrases.length - alignedNames,
      alignedNames,
    },
  };
}

async function mergeAll(args, toLabelDir, cacheDir) {
  const outJsonl = path.join(args.artifactsDir, 'data', 'v4', 'sonnet-book-12k-labelled.jsonl');
  const outStats = path.join(args.artifactsDir, 'data', 'v4', 'sonnet-book-12k-stats.json');
  const lines = [];
  const perLang = [];

  for (const lang of APP_LANGUAGES) {
    const srcPath = path.join(toLabelDir, `${lang}.json`);
    const cachePath = path.join(cacheDir, `${lang}.json`);
    if (!existsSync(srcPath) || !existsSync(cachePath)) continue;
    const rows = JSON.parse(await readFile(srcPath, 'utf8'));
    const cache = JSON.parse(await readFile(cachePath, 'utf8'));

    let labelled = 0;
    let totalSpans = 0;
    let droppedSpans = 0;
    let fixedCount = 0;
    let nameCount = 0;
    let withFixed = 0;

    for (const row of rows) {
      const c = cache[row.id];
      if (!c) continue;
      const { record, stats } = alignEntry(row, c);
      lines.push(JSON.stringify(record));
      labelled++;
      totalSpans += stats.totalCandidateSpans;
      droppedSpans += stats.droppedSpans;
      fixedCount += stats.alignedFixed;
      nameCount += stats.alignedNames;
      if (stats.alignedFixed > 0) withFixed++;
    }
    const dropRate = totalSpans > 0 ? droppedSpans / totalSpans : 0;
    perLang.push({
      lang,
      target: rows.length,
      labelled,
      totalCandidateSpans: totalSpans,
      droppedSpans,
      dropRatePct: +(dropRate * 100).toFixed(2),
      alignedFixed: fixedCount,
      alignedNames: nameCount,
      avgFixedPerSent: +(fixedCount / Math.max(1, labelled)).toFixed(3),
      pctWithFixed: +((withFixed / Math.max(1, labelled)) * 100).toFixed(1),
    });
  }

  await writeFile(outJsonl, lines.join('\n') + (lines.length ? '\n' : ''), 'utf8');
  const totalLabelled = perLang.reduce((a, b) => a + b.labelled, 0);
  const summary = { totalLabelled, perLang };
  await writeFile(outStats, JSON.stringify(summary, null, 2) + '\n', 'utf8');
  console.log(`Merged ${totalLabelled} sentences -> ${outJsonl}`);
  console.log('| Lang | Labelled / Target | Fixed | Names | Avg Fixed/S | % w/ Fixed | Drop Rate |');
  console.log('| --- | ---: | ---: | ---: | ---: | ---: | ---: |');
  for (const r of perLang) {
    console.log(
      `| \`${r.lang}\` | ${r.labelled} / ${r.target} | ${r.alignedFixed} | ${r.alignedNames} | ${r.avgFixedPerSent} | ${r.pctWithFixed}% | ${r.dropRatePct}% |`,
    );
  }
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const toLabelDir = path.join(args.artifactsDir, 'data', 'v4', 'to_label');
  const cacheDir = path.join(args.artifactsDir, 'cache', 'v4-sonnet');
  await mkdir(cacheDir, { recursive: true });

  if (args.mergeOnly) {
    await mergeAll(args, toLabelDir, cacheDir);
    return;
  }

  for (const lang of args.langs) {
    const srcPath = path.join(toLabelDir, `${lang}.json`);
    if (!existsSync(srcPath)) {
      console.warn(`Missing ${srcPath}; run mine-v4-sonnet-pool.py first.`);
      continue;
    }
    const rows = JSON.parse(await readFile(srcPath, 'utf8'));
    const cachePath = path.join(cacheDir, `${lang}.json`);
    const cache = existsSync(cachePath) ? JSON.parse(await readFile(cachePath, 'utf8')) : {};
    const pending = rows.filter((r) => !cache[r.id]);
    if (pending.length === 0) {
      console.log(`${lang}: already complete (${Object.keys(cache).length}/${rows.length})`);
      continue;
    }
    console.log(`${lang}: ${pending.length}/${rows.length} pending`);
    const totalBatches = Math.ceil(pending.length / args.batch);
    for (let i = 0; i < pending.length; i += args.batch) {
      const chunk = pending.slice(i, i + args.batch);
      const bNum = Math.floor(i / args.batch) + 1;
      const prompt = buildPrompt(lang, chunk);
      console.log(`Labelling ${lang} batch ${bNum}/${totalBatches} (${chunk.length} sents)...`);
      let reply;
      try {
        reply = callClaude(args.model, prompt);
      } catch (err) {
        if (err.fatalClaude || !(err instanceof SyntaxError)) {
          console.error(`FATAL ${lang} batch ${bNum}/${totalBatches}: ${err.message}`);
          process.exit(2);
        }
        console.warn(`  retrying ${lang} batch ${bNum}/${totalBatches} after JSON error: ${err.message}`);
        try {
          reply = callClaude(
            args.model,
            `${prompt}\n\nIMPORTANT: Return strict valid JSON only. No prose, no fences, no unescaped double quotes.`,
          );
        } catch (err2) {
          console.error(`FATAL ${lang} batch ${bNum}/${totalBatches} retry failed: ${err2.message}`);
          process.exit(2);
        }
      }
      const validIds = new Set(chunk.map((c) => c.id));
      let added = 0;
      for (const item of reply) {
        if (item?.id && validIds.has(item.id)) {
          cache[item.id] = normalizePhraseList(item);
          added++;
        }
      }
      await writeFile(cachePath, JSON.stringify(cache, null, 2) + '\n', 'utf8');
      if (added < chunk.length) {
        console.warn(`  ${lang} batch ${bNum}: received ${added}/${chunk.length} items (missing will resume on rerun)`);
      }
    }
    console.log(`${lang}: DONE (${Object.keys(cache).length}/${rows.length})`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
