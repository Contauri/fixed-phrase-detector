#!/usr/bin/env node
// Judges extracted real-book MWE candidates in batches using either local `claude -p` or
// OpenRouter, caches every verdict for resumability, and prints a precision-vs-yield sweep table
// per language to guide updates to config/thresholds.json.
//
// Usage:
//   node tool/judge-book-candidates.mjs --judge claude --model sonnet [--langs en,es] [--batch 25]
//   OPENROUTER_API_KEY=... node tool/judge-book-candidates.mjs --judge openrouter --model anthropic/claude-sonnet-4.5

import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { APP_LANGUAGES } from '../src/languages.mjs';

const TOOL_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(TOOL_DIR, '..');
const CACHE_ROOT = path.join(REPO_ROOT, 'cache', 'book-judge');
const OPENROUTER_URL = 'https://openrouter.ai/api/v1/chat/completions';

const sigmoid = (x) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, x))));

function parseArgs(argv) {
  const args = {
    judge: 'claude',
    model: 'sonnet',
    langs: [...APP_LANGUAGES],
    batch: 25,
    sweepOnly: false,
    booksDir: path.join(REPO_ROOT, 'data', 'books'),
    cacheTag: '',
    reuseCache: '',
    reuseSamples: '',
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--judge' && argv[i + 1]) args.judge = argv[++i];
    else if (argv[i] === '--model' && argv[i + 1]) args.model = argv[++i];
    else if (argv[i] === '--langs' && argv[i + 1]) args.langs = argv[++i].split(',').map((s) => s.trim());
    else if (argv[i] === '--batch' && argv[i + 1]) args.batch = Number(argv[++i]);
    else if (argv[i] === '--sweep-only') args.sweepOnly = true;
    else if (argv[i] === '--books-dir' && argv[i + 1]) args.booksDir = path.resolve(argv[++i]);
    else if (argv[i] === '--cache-tag' && argv[i + 1]) args.cacheTag = argv[++i];
    else if (argv[i] === '--reuse-cache' && argv[i + 1]) args.reuseCache = argv[++i];
    else if (argv[i] === '--reuse-samples' && argv[i + 1]) args.reuseSamples = argv[++i];
  }
  return args;
}

function buildPrompt(lang, batch) {
  const lines = batch.map((c, idx) => `${idx + 1}. id="${c.id}" | phrase="${c.phrase}" | sentence="${c.sentence}"`);
  return [
    `You are evaluating fixed-phrase (multiword expression) highlights for an A2-B2 language learner reading a book in language "${lang}".`,
    'For each item, suppose the learner double-tapped a word inside `phrase` and the app highlighted the whole `phrase` together (discontinuous phrases use " … ").',
    'Classify each item:',
    '- GOOD: clearly helpful fixed expression, idiom, phrasal verb, separable verb, reflexive verb, or light-verb construction worth learning as one unit (e.g. "worn out", "given up", "in spite of", "ruft … an").',
    '- OK: reasonable semi-fixed collocation or conventional pairing that is acceptable to highlight together.',
    '- BAD: ordinary compositional combination, partial/broken phrase missing a required word, wrong word attached, or proper name.',
    'Return ONLY a JSON array (no prose, no code fences, no double quotes inside reason strings) with one object per item:',
    '[{"id":"...","verdict":"GOOD"|"OK"|"BAD","reason":"short 3-8 word reason"}]',
    '',
    'Items:',
    ...lines,
  ].join('\n');
}

function extractJsonArray(text) {
  const cleaned = text.trim().replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '');
  const start = cleaned.indexOf('[');
  const end = cleaned.lastIndexOf(']');
  if (start < 0 || end <= start) throw new Error(`No JSON array in judge reply: ${cleaned.slice(0, 240)}`);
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
  if (envelope.is_error) throw new Error(`claude error: ${envelope.result || 'unknown'}`);
  return extractJsonArray(String(envelope.result || ''));
}

async function callOpenRouter(model, prompt) {
  const key = process.env.OPENROUTER_API_KEY?.trim();
  if (!key) throw new Error('Set OPENROUTER_API_KEY in the environment when using --judge openrouter');
  const res = await fetch(OPENROUTER_URL, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${key}`,
      'Content-Type': 'application/json',
      'X-Title': 'Contauri fixed-phrase-detector threshold calibration',
    },
    body: JSON.stringify({
      model,
      messages: [{ role: 'user', content: prompt }],
      temperature: 0,
    }),
    signal: AbortSignal.timeout(90_000),
  });
  if (!res.ok) throw new Error(`OpenRouter HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
  const data = await res.json();
  const content = data.choices?.[0]?.message?.content || '';
  return extractJsonArray(String(content));
}

function passesPoint(cand, tokLogit, pairLogit) {
  const softProb = sigmoid(tokLogit) * 0.8;
  const tProbs = cand.tok_logits.map(sigmoid);
  if (Math.min(...tProbs) < softProb) return false;
  if (Math.max(...cand.tok_logits) < tokLogit) return false;
  const minPairProb = sigmoid(pairLogit) * 0.7;
  return sigmoid(cand.mean_pair_logit) >= sigmoid(pairLogit) && sigmoid(cand.min_pair_logit) >= minPairProb;
}

function printSweep(lang, payload, allCands, verdicts) {
  const judged = payload.samples.filter((s) => verdicts[s.id]);
  if (judged.length === 0) {
    console.log(`\n### ${lang}: no verdicts yet`);
    return;
  }
  const strataSizes = payload.strataSizes;
  const judgedPerStratum = { hp: 0, f1_to_hp: 0, floor_to_f1: 0 };
  for (const s of judged) judgedPerStratum[s.stratum] = (judgedPerStratum[s.stratum] || 0) + 1;
  const weightOf = (stratum) => {
    const n = judgedPerStratum[stratum] || 0;
    return n > 0 ? (strataSizes[stratum] || 0) / n : 0;
  };

  console.log(
    `\n### ${lang} (scored=${payload.scoredSentences} sents, judged=${judged.length}, current HP=${payload.currentHpLogits.join('/')}, F1=${payload.currentF1Logits.join('/')})`,
  );
  console.log('| Tok | Pair | Yield/20s | Est P(GOOD+OK) | Est P(GOOD) | Sample hits | Sample BAD |');
  console.log('| ---: | ---: | ---: | ---: | ---: | ---: | ---: |');

  const tokGrid = [1.0, 1.5, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.7, 5.2, 5.8];
  const pairGrid = [-0.6, 0.4, 1.2, 2.0, 3.0, 4.0];
  const candidates = [];

  for (const tl of tokGrid) {
    for (const pl of pairGrid) {
      const totalHits = allCands.filter((c) => passesPoint(c, tl, pl)).length;
      const yield20 = (totalHits / Math.max(1, payload.scoredSentences)) * 20.0;
      let wGoodOk = 0;
      let wGood = 0;
      let wTotal = 0;
      let sHits = 0;
      let sBad = 0;
      for (const s of judged) {
        if (!passesPoint(s, tl, pl)) continue;
        const w = weightOf(s.stratum);
        const v = verdicts[s.id].verdict;
        wTotal += w;
        sHits++;
        if (v === 'GOOD' || v === 'OK') wGoodOk += w;
        if (v === 'GOOD') wGood += w;
        if (v === 'BAD') sBad++;
      }
      if (wTotal === 0) continue;
      const pGoodOk = wGoodOk / wTotal;
      const pGood = wGood / wTotal;
      candidates.push({ tl, pl, yield20, pGoodOk, pGood, sHits, sBad });
    }
  }

  // Show best pair per token logit (highest yield with P(GOOD+OK) >= 0.88, else best P(GOOD+OK)).
  const shown = [];
  for (const tl of tokGrid) {
    const rowGroup = candidates.filter((r) => r.tl === tl);
    if (rowGroup.length === 0) continue;
    const good = rowGroup.filter((r) => r.pGoodOk >= 0.88).sort((a, b) => b.yield20 - a.yield20);
    const pick = good[0] || rowGroup.sort((a, b) => b.pGoodOk - a.pGoodOk || b.yield20 - a.yield20)[0];
    shown.push(pick);
    console.log(
      `| ${pick.tl.toFixed(1)} | ${pick.pl.toFixed(1)} | ${pick.yield20.toFixed(2)} | ${(pick.pGoodOk * 100).toFixed(1)}% | ${(pick.pGood * 100).toFixed(1)}% | ${pick.sHits} | ${pick.sBad} |`,
    );
  }

  const best90 = shown.filter((r) => r.pGoodOk >= 0.9).sort((a, b) => b.yield20 - a.yield20)[0];
  if (best90) {
    console.log(
      `Recommended >=90% GOOD+OK: tok_logit=${best90.tl.toFixed(1)}, pair_logit=${best90.pl.toFixed(1)} (${best90.yield20.toFixed(2)}/20s, ${(best90.pGoodOk * 100).toFixed(1)}% GOOD+OK)`,
    );
  }
  const badExamples = judged
    .filter((s) => verdicts[s.id].verdict === 'BAD' && s.stratum !== 'floor_to_f1')
    .slice(0, 5)
    .map((s) => `"${s.phrase}" (${s.min_tok_logit}/${s.max_tok_logit}: ${verdicts[s.id].reason})`);
  if (badExamples.length > 0) console.log(`Sample BAD in F1..HP+: ${badExamples.join('; ')}`);
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const sampleDir = path.join(args.booksDir, 'judge_sample');
  const allDir = path.join(args.booksDir, 'all_candidates');
  const safeModel = args.model.replace(/[^a-zA-Z0-9._-]+/g, '_');
  const safeTag = args.cacheTag.replace(/[^a-zA-Z0-9._-]+/g, '_');
  const cacheName = safeTag ? `${args.judge}-${safeModel}-${safeTag}` : `${args.judge}-${safeModel}`;
  const cacheDir = path.join(CACHE_ROOT, cacheName);
  await mkdir(cacheDir, { recursive: true });

  for (const lang of args.langs) {
    const samplePath = path.join(sampleDir, `${lang}.json`);
    const allPath = path.join(allDir, `${lang}.json`);
    if (!existsSync(samplePath) || !existsSync(allPath)) {
      console.warn(`Missing extracted candidates for ${lang}; run extract-book-candidates.py first.`);
      continue;
    }
    const payload = JSON.parse(await readFile(samplePath, 'utf8'));
    const allCands = JSON.parse(await readFile(allPath, 'utf8'));
    const cachePath = path.join(cacheDir, `${lang}.json`);
    const verdicts = existsSync(cachePath) ? JSON.parse(await readFile(cachePath, 'utf8')) : {};

    if (!args.sweepOnly && args.reuseCache && args.reuseSamples) {
      const cacheDirs = args.reuseCache.split(',').map((s) => path.resolve(s.trim())).filter(Boolean);
      const sampleDirs = args.reuseSamples.split(',').map((s) => path.resolve(s.trim())).filter(Boolean);
      const byText = new Map();
      for (let i = 0; i < Math.min(cacheDirs.length, sampleDirs.length); i++) {
        const reuseCachePath = path.join(cacheDirs[i], `${lang}.json`);
        const reuseSamplesPath = path.join(sampleDirs[i], `${lang}.json`);
        if (!existsSync(reuseCachePath) || !existsSync(reuseSamplesPath)) continue;
        const priorVerdicts = JSON.parse(await readFile(reuseCachePath, 'utf8'));
        const priorPayload = JSON.parse(await readFile(reuseSamplesPath, 'utf8'));
        for (const row of priorPayload.samples || []) {
          const prior = priorVerdicts[row.id];
          if (prior && ['GOOD', 'OK', 'BAD'].includes(prior.verdict)) {
            byText.set(`${row.sentence}\0${row.phrase}`, {
              verdict: prior.verdict,
              reason: String(prior.reason || '').slice(0, 80),
            });
          }
        }
      }
      if (byText.size > 0) {
        let reused = 0;
        for (const s of payload.samples) {
          if (verdicts[s.id]) continue;
          const hit = byText.get(`${s.sentence}\0${s.phrase}`);
          if (hit) {
            verdicts[s.id] = hit;
            reused++;
          }
        }
        if (reused > 0) {
          await writeFile(cachePath, JSON.stringify(verdicts, null, 2) + '\n', 'utf8');
        }
        console.log(`Reused ${reused}/${payload.samples.length} verdicts for ${lang} from ${cacheDirs.length} cache(s)`);
      }
    }

    if (!args.sweepOnly) {
      const pending = payload.samples.filter((s) => !verdicts[s.id]);
      for (let i = 0; i < pending.length; i += args.batch) {
        const chunk = pending.slice(i, i + args.batch);
        const prompt = buildPrompt(lang, chunk);
        console.log(`Judging ${lang} batch ${Math.floor(i / args.batch) + 1}/${Math.ceil(pending.length / args.batch)} (${chunk.length} items) via ${args.judge}/${args.model}...`);
        let reply;
        try {
          reply = args.judge === 'claude' ? callClaude(args.model, prompt) : await callOpenRouter(args.model, prompt);
        } catch (err) {
          if (!(err instanceof SyntaxError)) throw err;
          console.warn(`  retrying ${lang} batch after JSON parse error: ${err.message}`);
          const strictPrompt = `${prompt}\n\nIMPORTANT: Output valid strict JSON only. Escape or omit quotes inside reason values.`;
          reply = args.judge === 'claude' ? callClaude(args.model, strictPrompt) : await callOpenRouter(args.model, strictPrompt);
        }
        for (const item of reply) {
          if (item?.id && ['GOOD', 'OK', 'BAD'].includes(item.verdict)) {
            verdicts[item.id] = { verdict: item.verdict, reason: String(item.reason || '').slice(0, 80) };
          }
        }
        await writeFile(cachePath, JSON.stringify(verdicts, null, 2) + '\n', 'utf8');
      }
    }

    printSweep(lang, payload, allCands, verdicts);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
