// Cascaded 3-teacher OpenRouter labeller for the 12-language fixed-phrase (MWE) pipeline.
// Uses default_b1 (single sentence, default reasoning, enforce_distillable_text: true).

import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { existsSync, createWriteStream } from 'node:fs';
import { createHash } from 'node:crypto';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { APP_LANGUAGES } from './languages.mjs';
import { tokenizeSurface, validateAndAlign } from './align.mjs';
import { ALLOWED_TYPES, RESPONSE_SCHEMA, buildSystemPrompt, buildUserPrompt } from './prompts.mjs';

const SRC_DIR = path.dirname(fileURLToPath(import.meta.url));
const MWE_ROOT = path.resolve(SRC_DIR, '..');
const DATA_DIR = path.join(MWE_ROOT, 'data');
const CACHE_ROOT = path.join(MWE_ROOT, 'cache', 'openrouter');
const EVAL_DIR = path.join(DATA_DIR, 'eval');
const EVAL_PRELABEL_DIR = path.join(DATA_DIR, 'eval-prelabelled');

const ENDPOINT = 'https://openrouter.ai/api/v1/chat/completions';

const REQUEST_TIMEOUT_MS = 90_000;
const MAX_RETRIES = 8;
const UNLABELLED_EVAL_LANGS = ['es', 'ca', 'de', 'it', 'pl', 'ru', 'uk'];

export const TEACHERS = {
  qwen: {
    id: 'qwen/qwen4-35b-a3b',
    short: 'qwen4-35b-a3b',
    company: 'Alibaba',
    pIn: 0.02,
    pOut: 0.15,
  },
  mistral: {
    id: 'mistralai/mistral-5-nano',
    short: 'mistral-5-nano',
    company: 'Mistral',
    pIn: 0.052,
    pOut: 0.15,
  },
  deepseek: {
    id: 'deepseek/deepseek-v4.1-flash-1214',
    short: 'deepseek-v4.1-flash',
    company: 'DeepSeek',
    pIn: 0.034,
    pOut: 0.6,
  },
};

const TYPE_TIE_ORDER = ['mistral-5-nano', 'deepseek-v4.1-flash', 'qwen4-35b-a3b'];

function spanKey(tokens) {
  return tokens.join(',');
}

export function shouldRunTieBreaker(mode, qwenPhrases, mistralPhrases) {
  if (mode === 'full3') return true;
  if (mode === 'cascade-pos') {
    return qwenPhrases.length > 0 || mistralPhrases.length > 0;
  }
  if (mode === 'cascade-strict') {
    const qSet = new Set(qwenPhrases.map((p) => spanKey(p.tokens)));
    const mSet = new Set(mistralPhrases.map((p) => spanKey(p.tokens)));
    if (qSet.size !== mSet.size) return true;
    for (const k of qSet) {
      if (!mSet.has(k)) return true;
    }
    return false;
  }
  throw new Error(`Unknown cascade mode: ${mode}`);
}

function pickMajorityType(typeVotes) {
  const counts = new Map();
  for (const { type } of typeVotes) {
    counts.set(type, (counts.get(type) || 0) + 1);
  }
  let bestCount = -1;
  let tied = [];
  for (const [type, count] of counts.entries()) {
    if (count > bestCount) {
      bestCount = count;
      tied = [type];
    } else if (count === bestCount) {
      tied.push(type);
    }
  }
  if (tied.length === 1) return tied[0];
  for (const modelName of TYPE_TIE_ORDER) {
    const hit = typeVotes.find((v) => v.model === modelName && tied.includes(v.type));
    if (hit) return hit.type;
  }
  return tied[0];
}

export function mergeTeacherVotes(teacherResults) {
  const bySpan = new Map();
  for (const [modelName, res] of Object.entries(teacherResults)) {
    if (!res || !Array.isArray(res.phrases)) continue;
    const seenForModel = new Set();
    for (const p of res.phrases) {
      const k = spanKey(p.tokens);
      if (seenForModel.has(k)) continue;
      seenForModel.add(k);
      if (!bySpan.has(k)) {
        bySpan.set(k, {
          tokens: [...p.tokens],
          text: p.text,
          isDiscontinuous: Boolean(p.isDiscontinuous),
          voters: [],
          typeVotes: [],
        });
      }
      const entry = bySpan.get(k);
      entry.voters.push(modelName);
      entry.typeVotes.push({ model: modelName, type: p.type });
    }
  }

  const phrases = [];
  const singleVotes = [];
  for (const entry of bySpan.values()) {
    const merged = {
      tokens: entry.tokens,
      text: entry.text,
      type: pickMajorityType(entry.typeVotes),
      isDiscontinuous: entry.isDiscontinuous,
      votes: entry.voters.length,
      voters: entry.voters,
    };
    if (entry.voters.length >= 2) phrases.push(merged);
    else singleVotes.push(merged);
  }
  phrases.sort((a, b) => a.tokens[0] - b.tokens[0] || a.tokens.length - b.tokens.length);
  singleVotes.sort((a, b) => a.tokens[0] - b.tokens[0] || a.tokens.length - b.tokens.length);
  return { phrases, singleVotes };
}

function parseArgs(argv) {
  const args = {
    input: path.join(DATA_DIR, 'pilot', 'pilot-12k.jsonl'),
    output: path.join(DATA_DIR, 'pilot', 'pilot-12k-labelled.jsonl'),
    report: path.join(MWE_ROOT, 'reports', 'step2-pilot-labelling-report.md'),
    mode: 'cascade-pos',
    perLang: null,
    concurrency: 24,
    budget: 7.5,
    evalUnlabelled: false,
    evalLangs: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--input') args.input = path.resolve(argv[++i]);
    else if (a === '--output') args.output = path.resolve(argv[++i]);
    else if (a === '--report') args.report = path.resolve(argv[++i]);
    else if (a === '--mode') args.mode = argv[++i];
    else if (a === '--per-lang') args.perLang = Number.parseInt(argv[++i], 10);
    else if (a === '--concurrency') args.concurrency = Number.parseInt(argv[++i], 10);
    else if (a === '--budget') args.budget = Number.parseFloat(argv[++i]);
    else if (a === '--eval-unlabelled') args.evalUnlabelled = true;
    else if (a === '--eval-langs')
      args.evalLangs = argv[++i]
        .split(',')
        .map((x) => x.trim())
        .filter(Boolean);
    else throw new Error(`Unknown CLI argument: ${a}`);
  }
  if (!['cascade-pos', 'cascade-strict', 'full3'].includes(args.mode)) {
    throw new Error(`Invalid --mode: ${args.mode}`);
  }
  if (!Number.isFinite(args.concurrency) || args.concurrency < 1) {
    throw new Error(`Invalid --concurrency: ${args.concurrency}`);
  }
  if (!Number.isFinite(args.budget) || args.budget <= 0) {
    throw new Error(`Invalid --budget: ${args.budget}`);
  }
  return args;
}

let cachedApiKey = null;
function getApiKey() {
  if (cachedApiKey) return cachedApiKey;
  const key = process.env.OPENROUTER_API_KEY?.trim();
  if (!key) throw new Error('Set OPENROUTER_API_KEY in the environment before running label-cascade.mjs');
  cachedApiKey = key;
  return key;
}

function hashPayload(obj) {
  return createHash('sha256').update(JSON.stringify(obj)).digest('hex');
}

function cachePathFor(teacherShort, hash) {
  return path.join(CACHE_ROOT, teacherShort, hash.slice(0, 2), `${hash}.json`);
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function usageCost(usage, teacher) {
  if (typeof usage?.cost === 'number' && usage.cost > 0) return usage.cost;
  const pTok = usage?.prompt_tokens || 0;
  const cTok = usage?.completion_tokens || 0;
  return (pTok * teacher.pIn + cTok * teacher.pOut) / 1_000_000;
}

async function writeFileAtomic(destPath, content) {
  await mkdir(path.dirname(destPath), { recursive: true });
  const tmpPath = `${destPath}.${process.pid}.${Math.random().toString(16).slice(2)}.tmp`;
  await writeFile(tmpPath, content, 'utf8');
  await rename(tmpPath, destPath);
}

async function runPool(items, concurrency, fn) {
  const out = Array.from({ length: items.length });
  let idx = 0;
  await Promise.all(
    Array.from({ length: Math.min(concurrency, items.length) }, async () => {
      while (true) {
        const i = idx++;
        if (i >= items.length) break;
        out[i] = await fn(items[i], i);
      }
    }),
  );
  return out;
}

function createRunner(budgetUsd) {
  const sysPrompts = new Map();
  for (const lang of APP_LANGUAGES) {
    sysPrompts.set(lang, buildSystemPrompt(lang));
  }
  const modelStats = {};
  for (const t of Object.values(TEACHERS)) {
    modelStats[t.short] = {
      liveCalls: 0,
      cacheHits: 0,
      liveSpendUsd: 0,
      totalCostUsd: 0,
      promptTokens: 0,
      completionTokens: 0,
      reasoningTokens: 0,
      parseErrors: 0,
      alignFailures: 0,
      invalidEntries: 0,
      retries: 0,
    };
  }
  let totalLiveSpendUsd = 0;

  async function callTeacher(teacher, lang, sent, label) {
    const body = {
      model: teacher.id,
      messages: [
        { role: 'system', content: sysPrompts.get(lang) },
        { role: 'user', content: buildUserPrompt(sent) },
      ],
      temperature: 0,
      provider: { enforce_distillable_text: true },
      response_format: RESPONSE_SCHEMA,
    };
    const key = hashPayload(body);
    const cp = cachePathFor(teacher.short, key);
    const st = modelStats[teacher.short];

    if (existsSync(cp)) {
      try {
        const rec = JSON.parse(await readFile(cp, 'utf8'));
        st.cacheHits++;
        st.promptTokens += rec.usage?.prompt_tokens || 0;
        st.completionTokens += rec.usage?.completion_tokens || 0;
        st.reasoningTokens += rec.usage?.completion_tokens_details?.reasoning_tokens || 0;
        st.totalCostUsd += usageCost(rec.usage, teacher);
        return { rec, fromCache: true };
      } catch {
        // Corrupt cache file: remove and re-fetch cleanly.
        await rm(cp, { force: true });
      }
    }

    if (totalLiveSpendUsd >= budgetUsd) {
      throw new Error(
        `Budget cap ($${budgetUsd.toFixed(2)}) reached at $${totalLiveSpendUsd.toFixed(4)} before ${label}`,
      );
    }

    for (let attempt = 0; attempt <= MAX_RETRIES; attempt++) {
      const t0 = performance.now();
      let res;
      let text;
      try {
        res = await fetch(ENDPOINT, {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${getApiKey()}`,
            'Content-Type': 'application/json',
            'HTTP-Referer': 'https://contauri.app',
            'X-Title': 'Contauri fixed-phrase-detector',
          },
          body: JSON.stringify(body),
          signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
        });
        text = await res.text();
      } catch (err) {
        if (attempt === MAX_RETRIES) throw new Error(`Network failure (${label}): ${err.message}`, { cause: err });
        st.retries++;
        await sleep(Math.min(30_000, 1000 * 2 ** attempt) + Math.floor(Math.random() * 400));
        continue;
      }
      const latencyMs = Math.round(performance.now() - t0);

      if (res.status === 200) {
        const json = JSON.parse(text);
        const msg = json.choices?.[0]?.message || {};
        const rec = {
          modelId: teacher.id,
          latencyMs,
          providerUsed: json.provider || null,
          content: msg.content ?? '',
          usage: json.usage || {},
          timestamp: new Date().toISOString(),
        };
        await writeFileAtomic(cp, JSON.stringify(rec));
        const cost = usageCost(rec.usage, teacher);
        totalLiveSpendUsd += cost;
        st.liveCalls++;
        st.liveSpendUsd += cost;
        st.totalCostUsd += cost;
        st.promptTokens += rec.usage?.prompt_tokens || 0;
        st.completionTokens += rec.usage?.completion_tokens || 0;
        st.reasoningTokens += rec.usage?.completion_tokens_details?.reasoning_tokens || 0;
        return { rec, fromCache: false };
      }

      if (res.status === 401 || res.status === 402) {
        const err = new Error(`HTTP ${res.status} (${label}): ${text.slice(0, 300)}`);
        err.fatal = true;
        throw err;
      }

      if ((res.status === 429 || res.status >= 500) && attempt < MAX_RETRIES) {
        st.retries++;
        const ra = Number.parseInt(res.headers.get('retry-after') || '', 10);
        const waitMs =
          Number.isFinite(ra) && ra > 0 ? Math.min(30_000, ra * 1000) : Math.min(30_000, 1000 * 2 ** attempt);
        await sleep(waitMs + Math.floor(Math.random() * 500));
        continue;
      }

      throw new Error(`HTTP ${res.status} (${label}): ${text.slice(0, 400)}`);
    }
    throw new Error(`Exhausted retries for ${label}`);
  }

  async function labelOne(item, mode) {
    const tokens = item.tokens ?? tokenizeSurface(item.text);
    const sent = { text: item.text, tokens };
    const [qRes, mRes] = await Promise.all([
      callTeacher(TEACHERS.qwen, item.lang, sent, `${item.id}_qwen`),
      callTeacher(TEACHERS.mistral, item.lang, sent, `${item.id}_mistral`),
    ]);
    const qVal = validateAndAlign(qRes.rec.content, sent, ALLOWED_TYPES);
    const mVal = validateAndAlign(mRes.rec.content, sent, ALLOWED_TYPES);
    if (!qVal.valid) modelStats[TEACHERS.qwen.short].parseErrors++;
    modelStats[TEACHERS.qwen.short].alignFailures += qVal.alignFailures;
    modelStats[TEACHERS.qwen.short].invalidEntries += qVal.invalidEntries;
    if (!mVal.valid) modelStats[TEACHERS.mistral.short].parseErrors++;
    modelStats[TEACHERS.mistral.short].alignFailures += mVal.alignFailures;
    modelStats[TEACHERS.mistral.short].invalidEntries += mVal.invalidEntries;

    const teacherResults = {
      [TEACHERS.qwen.short]: { phrases: qVal.phrases, valid: qVal.valid, alignFailures: qVal.alignFailures },
      [TEACHERS.mistral.short]: { phrases: mVal.phrases, valid: mVal.valid, alignFailures: mVal.alignFailures },
    };

    const ranDeepseek = shouldRunTieBreaker(mode, qVal.phrases, mVal.phrases);
    if (ranDeepseek) {
      const dRes = await callTeacher(TEACHERS.deepseek, item.lang, sent, `${item.id}_deepseek`);
      const dVal = validateAndAlign(dRes.rec.content, sent, ALLOWED_TYPES);
      if (!dVal.valid) modelStats[TEACHERS.deepseek.short].parseErrors++;
      modelStats[TEACHERS.deepseek.short].alignFailures += dVal.alignFailures;
      modelStats[TEACHERS.deepseek.short].invalidEntries += dVal.invalidEntries;
      teacherResults[TEACHERS.deepseek.short] = {
        phrases: dVal.phrases,
        valid: dVal.valid,
        alignFailures: dVal.alignFailures,
      };
    }

    const merged = mergeTeacherVotes(teacherResults);
    return {
      ...item,
      tokens,
      mode,
      ranDeepseek,
      teachersCalled: Object.keys(teacherResults),
      phrases: merged.phrases,
      singleVotes: merged.singleVotes,
      parseErrors:
        (qVal.valid ? 0 : 1) +
        (mVal.valid ? 0 : 1) +
        (ranDeepseek && !teacherResults[TEACHERS.deepseek.short].valid ? 1 : 0),
      alignFailures:
        qVal.alignFailures +
        mVal.alignFailures +
        (ranDeepseek ? teacherResults[TEACHERS.deepseek.short].alignFailures : 0),
    };
  }

  return {
    labelOne,
    modelStats,
    getTotalLiveSpendUsd: () => totalLiveSpendUsd,
  };
}

function summarizeByLang(records) {
  const byLang = {};
  for (const r of records) {
    if (!byLang[r.lang]) {
      byLang[r.lang] = {
        sentences: 0,
        deepseekCalls: 0,
        votes3: 0,
        votes2: 0,
        votes1: 0,
        nonNameGte2: 0,
        nameGte2: 0,
        parseErrors: 0,
        alignFailures: 0,
      };
    }
    const b = byLang[r.lang];
    b.sentences++;
    if (r.ranDeepseek) b.deepseekCalls++;
    b.parseErrors += r.parseErrors || 0;
    b.alignFailures += r.alignFailures || 0;
    for (const p of r.phrases) {
      if (p.votes === 3) b.votes3++;
      else if (p.votes === 2) b.votes2++;
      if (p.type === 'name') b.nameGte2++;
      else b.nonNameGte2++;
    }
    b.votes1 += r.singleVotes.length;
  }
  return byLang;
}

function buildReport({ title, mode, totalSentences, records, runner, elapsedSec, outputDesc }) {
  const byLang = summarizeByLang(records);
  const liveSpend = runner.getTotalLiveSpendUsd();
  const totalCostAll = Object.values(runner.modelStats).reduce((a, s) => a + s.totalCostUsd, 0);
  const totalDeepseek = records.filter((r) => r.ranDeepseek).length;
  const totalVotes3 = Object.values(byLang).reduce((a, b) => a + b.votes3, 0);
  const totalVotes2 = Object.values(byLang).reduce((a, b) => a + b.votes2, 0);
  const totalVotes1 = Object.values(byLang).reduce((a, b) => a + b.votes1, 0);
  const proj12k = totalSentences > 0 ? (totalCostAll / totalSentences) * 12_000 : 0;

  const lines = [];
  lines.push(`# ${title}`);
  lines.push(``);
  lines.push(`- Date: ${new Date().toISOString().slice(0, 10)}`);
  lines.push(`- Mode: \`${mode}\` (\`enforce_distillable_text: true\`, \`temperature: 0\`, \`default_b1\`)`);
  lines.push(`- Output: \`${outputDesc}\``);
  lines.push(`- Sentences labelled: ${totalSentences}`);
  lines.push(`- Elapsed time: ${(elapsedSec / 60).toFixed(1)} min (${elapsedSec.toFixed(1)} s)`);
  lines.push(
    `- DeepSeek trigger rate: ${((totalDeepseek / Math.max(1, totalSentences)) * 100).toFixed(1)}% (${totalDeepseek} of ${totalSentences})`,
  );
  lines.push(
    `- Phrase counts: ${totalVotes3} unanimous (3 of 3), ${totalVotes2} majority (2 of 3), ${totalVotes1} single-vote (1 of 3, masked in training loss)`,
  );
  lines.push(`- Live API spend: $${liveSpend.toFixed(4)}`);
  lines.push(
    `- Total value including cache hits: $${totalCostAll.toFixed(4)} (projected 12,000 sentences: $${proj12k.toFixed(2)})`,
  );
  lines.push(``);
  lines.push(`## Per-language summary`);
  lines.push(``);
  lines.push(
    `| Lang | Sentences | DeepSeek rate | 3 of 3 | 2 of 3 | 1 of 3 | Non-name (>=2) | Names (>=2) | Parse err | Align fail |`,
  );
  lines.push(`| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |`);
  for (const lang of APP_LANGUAGES) {
    const b = byLang[lang];
    if (!b) continue;
    lines.push(
      `| \`${lang}\` | ${b.sentences} | ${((b.deepseekCalls / b.sentences) * 100).toFixed(1)}% | ${b.votes3} | ${b.votes2} | ${b.votes1} | ${b.nonNameGte2} | ${b.nameGte2} | ${b.parseErrors} | ${b.alignFailures} |`,
    );
  }
  lines.push(``);
  lines.push(`## Per-model API usage`);
  lines.push(``);
  lines.push(
    `| Model | Live calls | Cache hits | Retries | Live spend | Total cost | Avg reason tok | Parse err | Align fail |`,
  );
  lines.push(`| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |`);
  for (const t of Object.values(TEACHERS)) {
    const s = runner.modelStats[t.short];
    const totalCalls = s.liveCalls + s.cacheHits;
    const avgReason = totalCalls > 0 ? s.reasoningTokens / totalCalls : 0;
    lines.push(
      `| \`${t.short}\` | ${s.liveCalls} | ${s.cacheHits} | ${s.retries} | $${s.liveSpendUsd.toFixed(4)} | $${s.totalCostUsd.toFixed(4)} | ${avgReason.toFixed(0)} | ${s.parseErrors} | ${s.alignFailures} |`,
    );
  }
  lines.push(``);
  return lines.join('\n');
}

function writeJsonl(filePath, items) {
  return new Promise((resolve, reject) => {
    const ws = createWriteStream(filePath, 'utf8');
    ws.on('error', reject);
    ws.on('finish', resolve);
    for (const item of items) ws.write(`${JSON.stringify(item)}\n`);
    ws.end();
  });
}

async function runEvalUnlabelled(args) {
  const runner = createRunner(args.budget);
  await mkdir(EVAL_PRELABEL_DIR, { recursive: true });
  const evalFiles = args.evalLangs && args.evalLangs.length > 0 ? args.evalLangs : UNLABELLED_EVAL_LANGS;
  const items = [];
  const metaByFile = new Map();
  for (const name of evalFiles) {
    const data = JSON.parse(await readFile(path.join(EVAL_DIR, `${name}.json`), 'utf8'));
    const lang = data.lang || name.split('_')[0];
    metaByFile.set(name, { ...data, lang });
    for (const split of ['val', 'test']) {
      (data[split] || []).forEach((s, idx) => {
        items.push({
          id: `eval_${name}_${split}_${String(idx).padStart(3, '0')}`,
          evalFile: name,
          lang,
          split,
          text: s.text,
          tokens: s.tokens,
          bucket: s.bucket,
          source: s.source,
          license: s.license,
          hash: s.hash,
        });
      });
    }
  }

  console.log(
    `=== Pre-labelling ${items.length} frozen eval sentences (${evalFiles.join(', ')}) mode=${args.mode} concurrency=${args.concurrency} budget=$${args.budget.toFixed(2)} ===`,
  );
  const t0 = performance.now();
  let done = 0;
  const labelled = await runPool(items, args.concurrency, async (item) => {
    const out = await runner.labelOne(item, args.mode);
    done++;
    if (done % 200 === 0 || done === items.length) {
      const elapsed = (performance.now() - t0) / 1000;
      const eta = done > 0 ? ((elapsed / done) * (items.length - done)) / 60 : 0;
      console.log(
        `  [progress] ${done}/${items.length} | spend=$${runner.getTotalLiveSpendUsd().toFixed(4)} | elapsed=${(elapsed / 60).toFixed(1)}m | eta=${eta.toFixed(1)}m`,
      );
    }
    return out;
  });
  const elapsedSec = (performance.now() - t0) / 1000;

  for (const name of evalFiles) {
    const orig = metaByFile.get(name);
    const val = labelled.filter((r) => r.evalFile === name && r.split === 'val');
    const test = labelled.filter((r) => r.evalFile === name && r.split === 'test');
    await writeFileAtomic(
      path.join(EVAL_PRELABEL_DIR, `${name}.json`),
      JSON.stringify(
        {
          lang: orig.lang,
          evalType: `${orig.evalType}_prelabelled_${args.mode}`,
          frozenAt: orig.frozenAt,
          prelabelledAt: new Date().toISOString().slice(0, 10),
          valCount: val.length,
          testCount: test.length,
          val,
          test,
        },
        null,
        2,
      ),
    );
  }

  const reportPath =
    args.report === path.join(MWE_ROOT, 'reports', 'step2-pilot-labelling-report.md')
      ? path.join(MWE_ROOT, 'reports', 'step2-eval-prelabel-report.md')
      : args.report;
  const md = buildReport({
    title: 'Step 2A frozen eval pre-labelling report',
    mode: args.mode,
    totalSentences: labelled.length,
    records: labelled,
    runner,
    elapsedSec,
    outputDesc: 'ml/mwe/data/eval-prelabelled/*.json',
  });
  await writeFileAtomic(reportPath, md);
  console.log(`\nWrote ${reportPath} | Live spend: $${runner.getTotalLiveSpendUsd().toFixed(4)}`);
}

async function runPilot(args) {
  const rawLines = (await readFile(args.input, 'utf8')).split(/\r?\n/).filter(Boolean);
  let items = rawLines.map((l) => JSON.parse(l));
  if (args.perLang !== null) {
    const seen = new Map();
    items = items.filter((it) => {
      const c = seen.get(it.lang) || 0;
      if (c >= args.perLang) return false;
      seen.set(it.lang, c + 1);
      return true;
    });
  }

  const runner = createRunner(args.budget);
  console.log(
    `=== Labelling ${items.length} sentences from ${path.relative(MWE_ROOT, args.input)} mode=${args.mode} concurrency=${args.concurrency} budget=$${args.budget.toFixed(2)} ===`,
  );
  const t0 = performance.now();
  let done = 0;
  let deepseekCalls = 0;
  let parseErrs = 0;
  let alignFails = 0;
  const labelled = await runPool(items, args.concurrency, async (item) => {
    const out = await runner.labelOne(item, args.mode);
    done++;
    if (out.ranDeepseek) deepseekCalls++;
    parseErrs += out.parseErrors;
    alignFails += out.alignFailures;
    if (done % 250 === 0 || done === items.length) {
      const elapsed = (performance.now() - t0) / 1000;
      const eta = done > 0 ? ((elapsed / done) * (items.length - done)) / 60 : 0;
      console.log(
        `  [progress] ${done}/${items.length} | spend=$${runner.getTotalLiveSpendUsd().toFixed(4)} | ds=${((deepseekCalls / done) * 100).toFixed(1)}% | parseErr=${parseErrs} alignFail=${alignFails} | elapsed=${(elapsed / 60).toFixed(1)}m | eta=${eta.toFixed(1)}m`,
      );
    }
    return out;
  });
  const elapsedSec = (performance.now() - t0) / 1000;

  await mkdir(path.dirname(args.output), { recursive: true });
  await writeJsonl(args.output, labelled);

  const md = buildReport({
    title: 'Step 2A pilot teacher labelling report',
    mode: args.mode,
    totalSentences: labelled.length,
    records: labelled,
    runner,
    elapsedSec,
    outputDesc: path.relative(path.resolve(MWE_ROOT, '../..'), args.output),
  });
  await writeFileAtomic(args.report, md);
  console.log(`\nWrote ${args.output} and ${args.report} | Live spend: $${runner.getTotalLiveSpendUsd().toFixed(4)}`);
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.evalUnlabelled) await runEvalUnlabelled(args);
  else await runPilot(args);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
