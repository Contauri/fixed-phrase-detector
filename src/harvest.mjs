// Step 1 corpus harvester, frozen eval builder, and Stage A pilot-12k generator.
// Makes zero paid LLM API calls.

import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { existsSync, createWriteStream } from 'node:fs';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  APP_LANGUAGES,
  CORPUS_REGISTRY,
  PARSEME_RAW_BASE,
  assertCommercialSafeRegistry,
  passesParsemeProvenanceFilter,
} from './languages.mjs';
import { filterAgainstEval, fiveGramSignatures, sentenceHash, tokenizeSurface } from './align.mjs';
import { classifyCandidate, isCleanSentence } from './miners.mjs';

const SRC_DIR = path.dirname(fileURLToPath(import.meta.url));
const MWE_ROOT = path.resolve(SRC_DIR, '..');
const DATA_DIR = path.join(MWE_ROOT, 'data');
const RAW_DIR = path.join(DATA_DIR, 'raw');
const EVAL_DIR = path.join(DATA_DIR, 'eval');
const PARSEME_TRAIN_DIR = path.join(DATA_DIR, 'parseme-train');
const POOL_DIR = path.join(DATA_DIR, 'pool');
const PILOT_DIR = path.join(DATA_DIR, 'pilot');
const REPORT_PATH = path.join(MWE_ROOT, 'reports', 'step1-corpus-report.md');

const POOL_TARGET_PER_LANG = 20_000;
const TATOEBA_RESERVOIR = 14_000;
const UD_CAP_PER_REPO = 18_000;
const WIKI_TARGET_PER_LANG = 10_000;
const WIKI_OFFSETS = [0, 500, 1500, 3000, 5000, 8000];
const PILOT_PER_LANG = 1_000;
const EVAL_TARGET_NON_PARSEME = 200;

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle(arr, rng) {
  const out = [...arr];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

async function fetchToFile(url, destPath, label, { retries = 3 } = {}) {
  if (existsSync(destPath)) return destPath;
  await mkdir(path.dirname(destPath), { recursive: true });
  for (let attempt = 0; attempt <= retries; attempt++) {
    const res = await fetch(url, { headers: { 'User-Agent': 'contauri-mwe-harvest/1.0' } });
    if (res.ok) {
      const buf = Buffer.from(await res.arrayBuffer());
      await writeFile(destPath, buf);
      return destPath;
    }
    if ((res.status === 429 || res.status >= 500) && attempt < retries) {
      const ra = Number.parseInt(res.headers.get('retry-after') || '', 10);
      const waitMs = Number.isFinite(ra) && ra > 0 ? Math.min(10_000, ra * 1000) : 1500 * 2 ** attempt;
      await new Promise((r) => setTimeout(r, waitMs));
      continue;
    }
    throw new Error(`HTTP ${res.status} fetching ${label} (${url})`);
  }
}

async function fetchTextCached(url, destPath, label) {
  await fetchToFile(url, destPath, label);
  return readFile(destPath, 'utf8');
}

function parseCuptOrConllu(raw, { withMwe = false } = {}) {
  const sentences = [];
  const blocks = raw.split(/\r?\n\r?\n+/);
  for (const block of blocks) {
    const lines = block.split(/\r?\n/).filter((l) => l.length > 0);
    if (lines.length === 0) continue;

    let sentId = '';
    let sourceSentId = '';
    let metaText = '';
    const rows = [];
    const mwtRanges = new Map();

    for (const line of lines) {
      if (line.startsWith('#')) {
        if (line.startsWith('# sent_id =')) sentId = line.slice('# sent_id ='.length).trim();
        else if (line.startsWith('# source_sent_id =')) sourceSentId = line.slice('# source_sent_id ='.length).trim();
        else if (line.startsWith('# text =')) metaText = line.slice('# text ='.length).trim();
        continue;
      }
      const cols = line.split('\t');
      if (cols.length < 10) continue;
      const idField = cols[0];
      if (idField.includes('.')) continue; // empty node
      if (idField.includes('-')) {
        const [a, b] = idField.split('-').map((x) => Number.parseInt(x, 10));
        if (Number.isFinite(a) && Number.isFinite(b)) {
          mwtRanges.set(a, { end: b, form: cols[1], spaceAfter: !(cols[9] || '').includes('SpaceAfter=No') });
        }
        continue;
      }
      const tokNum = Number.parseInt(idField, 10);
      if (!Number.isFinite(tokNum)) continue;
      rows.push({
        tokNum,
        form: cols[1],
        upos: cols[3],
        misc: cols[9] || '',
        mweCol: withMwe && cols.length >= 11 ? cols[10] : '*',
      });
    }
    if (rows.length === 0) continue;

    // Build surface tokens by collapsing MWT subtokens so reader tokenization stays intact.
    const tokens = [];
    const subToSurf = new Map();
    const textParts = [];
    let surfId = 1;
    let i = 0;
    while (i < rows.length) {
      const r = rows[i];
      const mwt = mwtRanges.get(r.tokNum);
      if (mwt) {
        const sid = surfId++;
        tokens.push({ id: sid, form: mwt.form, isPunct: !/[\p{L}\p{N}]/u.test(mwt.form) });
        textParts.push(mwt.form + (mwt.spaceAfter ? ' ' : ''));
        while (i < rows.length && rows[i].tokNum <= mwt.end) {
          subToSurf.set(rows[i].tokNum, sid);
          i++;
        }
      } else {
        const sid = surfId++;
        tokens.push({ id: sid, form: r.form, isPunct: r.upos === 'PUNCT' || !/[\p{L}\p{N}]/u.test(r.form) });
        const spaceAfter = !r.misc.includes('SpaceAfter=No');
        textParts.push(r.form + (spaceAfter ? ' ' : ''));
        subToSurf.set(r.tokNum, sid);
        i++;
      }
    }

    const text = (metaText || textParts.join('')).replaceAll(/\s+/g, ' ').trim();
    if (!text) continue;

    let mwes = [];
    if (withMwe) {
      const mweMap = new Map();
      for (const r of rows) {
        if (!r.mweCol || r.mweCol === '*' || r.mweCol === '_') continue;
        const surf = subToSurf.get(r.tokNum);
        if (!surf) continue;
        for (const part of r.mweCol.split(';')) {
          const [idStr, cat] = part.split(':');
          const mweId = Number.parseInt(idStr, 10);
          if (!Number.isFinite(mweId)) continue;
          if (!mweMap.has(mweId)) mweMap.set(mweId, { category: cat || 'MWE', ids: new Set() });
          if (cat) mweMap.get(mweId).category = cat;
          mweMap.get(mweId).ids.add(surf);
        }
      }
      mwes = [...mweMap.values()]
        .map((m) => {
          const tokenIds = [...m.ids].sort((a, b) => a - b);
          const isDiscontinuous =
            tokenIds.length > 1 && tokenIds[tokenIds.length - 1] - tokenIds[0] + 1 > tokenIds.length;
          return { category: m.category, tokenIds, isDiscontinuous };
        })
        .filter((m) => m.tokenIds.length >= 2);
    }

    sentences.push({ sentId, sourceSentId, text, tokens, mwes });
  }
  return sentences;
}

async function listUdConlluFiles(repo, maxFiles) {
  const indexCache = path.join(RAW_DIR, 'ud', repo, '_contents.json');
  let entries;
  if (existsSync(indexCache)) {
    entries = JSON.parse(await readFile(indexCache, 'utf8'));
  } else {
    const res = await fetch(`https://api.github.com/repos/UniversalDependencies/${repo}/contents`, {
      headers: { 'User-Agent': 'contauri-mwe-harvest/1.0' },
    });
    if (!res.ok) throw new Error(`HTTP ${res.status} listing ${repo}`);
    entries = await res.json();
    await mkdir(path.dirname(indexCache), { recursive: true });
    await writeFile(indexCache, JSON.stringify(entries), 'utf8');
  }
  const files = entries
    .map((e) => e.name)
    .filter((name) => typeof name === 'string' && name.endsWith('.conllu'))
    .sort((a, b) => {
      const rank = (n) => (n.includes('train') ? 0 : n.includes('dev') ? 1 : 2);
      return rank(a) - rank(b) || a.localeCompare(b);
    });
  return files.slice(0, maxFiles);
}

async function harvestUd(lang, cfg, rng) {
  const kept = [];
  let rawCount = 0;
  for (const ud of cfg.udRepos) {
    const files = await listUdConlluFiles(ud.repo, ud.maxFiles);
    const repoRows = [];
    for (const file of files) {
      const url = `https://raw.githubusercontent.com/UniversalDependencies/${ud.repo}/master/${file}`;
      const dest = path.join(RAW_DIR, 'ud', ud.repo, file);
      const text = await fetchTextCached(url, dest, `${ud.repo}/${file}`);
      const parsed = parseCuptOrConllu(text, { withMwe: false });
      rawCount += parsed.length;
      for (const s of parsed) {
        if (!isCleanSentence(lang, s.text, s.tokens, cfg.script)) continue;
        repoRows.push({
          text: s.text,
          tokens: s.tokens,
          source: ud.repo,
          license: ud.license,
          hash: sentenceHash(s.text),
          ...classifyCandidate(lang, s.text, s.tokens),
        });
      }
    }
    const sampled = repoRows.length > UD_CAP_PER_REPO ? shuffle(repoRows, rng).slice(0, UD_CAP_PER_REPO) : repoRows;
    kept.push(...sampled);
  }
  return { rows: kept, rawCount };
}

async function harvestTatoeba(lang, cfg, rng) {
  const bz2Path = path.join(RAW_DIR, 'tatoeba', `${cfg.iso3}_sentences.tsv.bz2`);
  await fetchToFile(cfg.tatoebaUrl, bz2Path, `tatoeba:${cfg.iso3}`);

  const reservoir = [];
  let seen = 0;
  let rawCount = 0;

  await new Promise((resolve, reject) => {
    const child = spawn('bzip2', ['-dc', bz2Path], { stdio: ['ignore', 'pipe', 'pipe'] });
    let stderr = '';
    child.stderr.on('data', (d) => {
      stderr += String(d);
    });
    const rl = createInterface({ input: child.stdout, crlfDelay: Infinity });
    rl.on('line', (line) => {
      rawCount++;
      const tab1 = line.indexOf('\t');
      if (tab1 < 0) return;
      const tab2 = line.indexOf('\t', tab1 + 1);
      if (tab2 < 0) return;
      const sentText = line
        .slice(tab2 + 1)
        .replaceAll(/\s+/g, ' ')
        .trim();
      const tokens = tokenizeSurface(sentText);
      if (!isCleanSentence(lang, sentText, tokens, cfg.script)) return;

      seen++;
      const build = () => ({
        text: sentText,
        tokens,
        source: `tatoeba:${cfg.iso3}`,
        license: cfg.tatoebaLicense,
        hash: sentenceHash(sentText),
        ...classifyCandidate(lang, sentText, tokens),
      });
      if (reservoir.length < TATOEBA_RESERVOIR) {
        reservoir.push(build());
      } else {
        const j = Math.floor(rng() * seen);
        if (j < TATOEBA_RESERVOIR) reservoir[j] = build();
      }
    });
    child.on('error', reject);
    child.on('close', (code) => {
      if (code === 0) resolve();
      else reject(new Error(`bzip2 exited ${code} for ${cfg.iso3}: ${stderr.slice(0, 200)}`));
    });
  });

  return { rows: reservoir, rawCount };
}

function splitWikiSentences(articleText) {
  const out = [];
  const paragraphs = String(articleText || '').split(/\n+/);
  for (const rawPara of paragraphs) {
    const para = rawPara.replaceAll(/\s+/g, ' ').trim();
    if (para.length < 40) continue;
    // Skip obvious headings or short labels with no sentence-ending punctuation.
    if (!/[.!?]/.test(para)) continue;
    const parts = para.split(/(?<=[.!?])\s+(?=[\p{Lu}«"„])/u);
    for (const part of parts) {
      const s = part.trim();
      if (s.length >= 20 && s.length <= 320) out.push(s);
    }
  }
  return out;
}

async function harvestWikipedia(lang, cfg, rng) {
  const rows = [];
  let rawCount = 0;
  for (const off of WIKI_OFFSETS) {
    const url = `https://datasets-server.huggingface.co/rows?dataset=wikimedia%2Fwikipedia&config=${encodeURIComponent(cfg.wikiConfig)}&split=train&offset=${off}&length=100`;
    const cachePath = path.join(RAW_DIR, 'wiki', `${lang}_${off}.json`);
    let payload;
    try {
      const existed = existsSync(cachePath);
      payload = JSON.parse(await fetchTextCached(url, cachePath, `wiki:${lang}@${off}`, { retries: 2 }));
      if (!existed) await new Promise((r) => setTimeout(r, 400));
    } catch (err) {
      console.log(`  [warn] wiki:${lang}@${off} skipped: ${err.message}`);
      break;
    }
    for (const row of payload.rows || []) {
      const text = row?.row?.text || '';
      const sents = splitWikiSentences(text);
      rawCount += sents.length;
      for (const s of sents) {
        const tokens = tokenizeSurface(s);
        if (!isCleanSentence(lang, s, tokens, cfg.script)) continue;
        rows.push({
          text: s,
          tokens,
          source: `wiki:${cfg.wikiConfig}`,
          license: cfg.wikiLicense,
          hash: sentenceHash(s),
          ...classifyCandidate(lang, s, tokens),
        });
      }
    }
  }
  const sampled = rows.length > WIKI_TARGET_PER_LANG ? shuffle(rows, rng).slice(0, WIKI_TARGET_PER_LANG) : rows;
  return { rows: sampled, rawCount };
}

async function harvestParseme(lang, cfg) {
  if (!cfg.parseme) return null;
  const spec = cfg.parseme;
  const loadGroup = async (files) => {
    const kept = [];
    let excluded = 0;
    for (const f of files) {
      const url = `${PARSEME_RAW_BASE}/${f.path}`;
      const dest = path.join(RAW_DIR, 'parseme', `${lang}_${spec.version}_${f.split}.cupt`);
      const text = await fetchTextCached(url, dest, `parseme:${lang}:${f.split}`);
      const parsed = parseCuptOrConllu(text, { withMwe: true });
      for (const s of parsed) {
        if (!passesParsemeProvenanceFilter(spec.filter, s.sentId, s.sourceSentId)) {
          excluded++;
          continue;
        }
        kept.push({
          sentId: s.sentId,
          sourceSentId: s.sourceSentId,
          text: s.text,
          tokens: s.tokens,
          mwes: s.mwes,
          hash: sentenceHash(s.text),
          split: f.split,
        });
      }
    }
    return { kept, excluded };
  };

  const evalRes = await loadGroup(spec.evalFiles);
  const trainRes = await loadGroup(spec.trainFiles);
  return {
    version: spec.version,
    license: spec.license,
    textLicense: spec.textLicense,
    evalRows: evalRes.kept,
    evalExcluded: evalRes.excluded,
    trainRows: trainRes.kept,
    trainExcluded: trainRes.excluded,
  };
}

function dedupeByHash(rows) {
  const seen = new Set();
  const out = [];
  for (const r of rows) {
    if (seen.has(r.hash)) continue;
    seen.add(r.hash);
    out.push(r);
  }
  return out;
}

function pickStratified(rows, total, ratios, rng) {
  const byBucket = {
    natural: shuffle(
      rows.filter((r) => r.bucket === 'natural'),
      rng,
    ),
    enriched: shuffle(
      rows.filter((r) => r.bucket === 'enriched'),
      rng,
    ),
    hard_neg: shuffle(
      rows.filter((r) => r.bucket === 'hard_neg'),
      rng,
    ),
  };
  const target = {
    natural: Math.round(total * ratios.natural),
    enriched: Math.round(total * ratios.enriched),
    hard_neg: total - Math.round(total * ratios.natural) - Math.round(total * ratios.enriched),
  };
  const chosen = [];
  const usedHashes = new Set();
  for (const b of ['enriched', 'hard_neg', 'natural']) {
    const take = byBucket[b].slice(0, target[b]);
    for (const item of take) {
      if (usedHashes.has(item.hash)) continue;
      usedHashes.add(item.hash);
      chosen.push(item);
    }
  }
  // Fill any shortfall from remaining rows deterministically.
  if (chosen.length < total) {
    const rest = shuffle(
      rows.filter((r) => !usedHashes.has(r.hash)),
      rng,
    );
    for (const item of rest) {
      if (chosen.length >= total) break;
      usedHashes.add(item.hash);
      chosen.push(item);
    }
  }
  return shuffle(chosen, rng);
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

function countBy(items, keyFn) {
  const map = {};
  for (const it of items) {
    const k = keyFn(it);
    map[k] = (map[k] || 0) + 1;
  }
  return map;
}

async function main() {
  assertCommercialSafeRegistry();
  for (const d of [RAW_DIR, EVAL_DIR, PARSEME_TRAIN_DIR, POOL_DIR, PILOT_DIR, path.dirname(REPORT_PATH)]) {
    await mkdir(d, { recursive: true });
  }

  const rng = mulberry32(967);
  const summaryRows = [];
  const pilotAll = [];

  for (const lang of APP_LANGUAGES) {
    const cfg = CORPUS_REGISTRY[lang];
    console.log(`\n=== Harvesting ${lang} ===`);
    const [udRes, tatRes, wikiRes, parsemeRes] = await Promise.all([
      harvestUd(lang, cfg, rng),
      harvestTatoeba(lang, cfg, rng),
      harvestWikipedia(lang, cfg, rng),
      harvestParseme(lang, cfg),
    ]);

    const combinedRaw = dedupeByHash([...udRes.rows, ...tatRes.rows, ...wikiRes.rows]);
    console.log(
      `  raw clean unique: ${combinedRaw.length} (ud=${udRes.rows.length}, tatoeba=${tatRes.rows.length}, wiki=${wikiRes.rows.length})`,
    );

    const evalHashes = new Set();
    const evalNgrams = new Set();
    const registerEval = (items) => {
      for (const s of items) {
        evalHashes.add(s.hash);
        for (const ng of fiveGramSignatures(s.tokens)) evalNgrams.add(ng);
      }
    };

    let valSet;
    let testSet;
    let evalType = 'stratified_unlabelled';
    let parsemeTrainKept = 0;
    let parsemeExcluded = 0;

    if (parsemeRes) {
      evalType = `PARSEME ${parsemeRes.version}`;
      let evalCandidates = dedupeByHash(parsemeRes.evalRows);
      let trainCandidates = dedupeByHash(parsemeRes.trainRows);
      // When a clean PARSEME dev split is tiny (such as Dutch with 10 sentences), freeze dev and train together for eval.
      if (evalCandidates.length < 40 && trainCandidates.length > 0) {
        evalCandidates = dedupeByHash([...evalCandidates, ...trainCandidates]);
        trainCandidates = [];
      }
      const evalUnique = shuffle(evalCandidates, rng);
      const mid = Math.floor(evalUnique.length / 2);
      valSet = evalUnique.slice(0, mid);
      testSet = evalUnique.slice(mid);
      registerEval([...valSet, ...testSet]);

      const trainFiltered = filterAgainstEval(trainCandidates, evalHashes, evalNgrams);
      parsemeTrainKept = trainFiltered.kept.length;
      parsemeExcluded = parsemeRes.evalExcluded + parsemeRes.trainExcluded;

      await writeFile(
        path.join(PARSEME_TRAIN_DIR, `${lang}.json`),
        JSON.stringify(
          {
            lang,
            source: `PARSEME ${parsemeRes.version}`,
            license: parsemeRes.license,
            textLicense: parsemeRes.textLicense,
            count: trainFiltered.kept.length,
            droppedExactOverlap: trainFiltered.droppedExact,
            droppedNgramOverlap: trainFiltered.droppedNgram,
            sentences: trainFiltered.kept,
          },
          null,
          2,
        ),
        'utf8',
      );
      console.log(
        `  PARSEME ${parsemeRes.version}: val=${valSet.length} test=${testSet.length} train=${parsemeTrainKept} (excludedNC=${parsemeExcluded})`,
      );
    } else {
      const picked = pickStratified(
        combinedRaw,
        EVAL_TARGET_NON_PARSEME,
        { natural: 0.5, enriched: 0.35, hard_neg: 0.15 },
        rng,
      );
      const mid = Math.floor(picked.length / 2);
      valSet = picked.slice(0, mid);
      testSet = picked.slice(mid);
      registerEval([...valSet, ...testSet]);
      console.log(`  Frozen stratified eval: val=${valSet.length} test=${testSet.length}`);
    }

    await writeFile(
      path.join(EVAL_DIR, `${lang}.json`),
      JSON.stringify(
        {
          lang,
          evalType,
          frozenAt: new Date().toISOString().slice(0, 10),
          valCount: valSet.length,
          testCount: testSet.length,
          val: valSet,
          test: testSet,
        },
        null,
        2,
      ),
      'utf8',
    );

    const leakFiltered = filterAgainstEval(combinedRaw, evalHashes, evalNgrams);
    const pool = pickStratified(
      leakFiltered.kept,
      Math.min(POOL_TARGET_PER_LANG, leakFiltered.kept.length),
      { natural: 0.5, enriched: 0.35, hard_neg: 0.15 },
      rng,
    );

    const pilotLang = pickStratified(
      pool,
      Math.min(PILOT_PER_LANG, pool.length),
      { natural: 0.5, enriched: 0.35, hard_neg: 0.15 },
      rng,
    ).map((item, idx) => ({
      id: `${lang}_${String(idx).padStart(4, '0')}`,
      lang,
      text: item.text,
      bucket: item.bucket,
      triggers: item.triggers,
      source: item.source,
      license: item.license,
      hash: item.hash,
    }));

    // Hard anti-leakage assertion for both pool and pilot.
    for (const item of pool) {
      if (evalHashes.has(item.hash)) {
        throw new Error(`Exact eval leakage detected in ${lang} pool`);
      }
      for (const ng of fiveGramSignatures(item.tokens)) {
        if (evalNgrams.has(ng)) {
          throw new Error(`5-gram eval leakage detected in ${lang} pool`);
        }
      }
    }

    const compactPool = pool.map((item, idx) => ({
      id: `${lang}_pool_${String(idx).padStart(5, '0')}`,
      lang,
      text: item.text,
      bucket: item.bucket,
      triggers: item.triggers,
      source: item.source,
      license: item.license,
      hash: item.hash,
    }));
    await writeJsonl(path.join(POOL_DIR, `${lang}.jsonl`), compactPool);
    pilotAll.push(...pilotLang);

    const poolBuckets = countBy(pool, (r) => r.bucket);
    const pilotBuckets = countBy(pilotLang, (r) => r.bucket);
    const poolSources = countBy(pool, (r) => (r.source.startsWith('UD_') ? 'ud' : r.source.split(':')[0]));
    console.log(
      `  pool=${pool.length} (ud=${poolSources.ud || 0} tat=${poolSources.tatoeba || 0} wiki=${poolSources.wiki || 0}; dropped exact=${leakFiltered.droppedExact} 5gram=${leakFiltered.droppedNgram}) | ` +
        `pilot=${pilotLang.length} (nat=${pilotBuckets.natural || 0} enr=${pilotBuckets.enriched || 0} neg=${pilotBuckets.hard_neg || 0})`,
    );

    summaryRows.push({
      lang,
      evalType,
      valCount: valSet.length,
      testCount: testSet.length,
      parsemeTrainKept,
      parsemeExcluded,
      droppedExact: leakFiltered.droppedExact,
      droppedNgram: leakFiltered.droppedNgram,
      poolTotal: pool.length,
      poolBuckets,
      poolSources,
      pilotTotal: pilotLang.length,
      pilotBuckets,
      udList: cfg.udRepos.map((u) => `${u.repo} (${u.license})`).join(', '),
    });
  }

  await writeJsonl(path.join(PILOT_DIR, 'pilot-12k.jsonl'), pilotAll);

  // Build concise reference report adhering to repo prose rules.
  const lines = [];
  lines.push(`# Step 1 corpus harvest and frozen eval report`);
  lines.push(``);
  lines.push(`- Date: ${new Date().toISOString().slice(0, 10)}`);
  lines.push(`- Paid LLM API spend: $0.00`);
  lines.push(`- Languages: ${APP_LANGUAGES.join(', ')} (all 12 \`AppLanguages\`)`);
  lines.push(`- Pilot file: \`ml/mwe/data/pilot/pilot-12k.jsonl\` (${pilotAll.length} sentences)`);
  lines.push(
    `- Anti-leakage check: exact normalized hash and 5-gram overlap asserted zero for every pool and pilot sentence against its language's frozen eval set.`,
  );
  lines.push(``);
  lines.push(`## Per-language counts`);
  lines.push(``);
  lines.push(
    `| Lang | Eval source | Val | Test | PARSEME train | Excluded NC | Dropped exact and 5-gram | Pool total | Pool sources (ud, tat, wiki) | Pool buckets (nat, enr, neg) | Pilot total |`,
  );
  lines.push(`| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- | ---: |`);
  for (const r of summaryRows) {
    const ps = `${r.poolSources.ud || 0}, ${r.poolSources.tatoeba || 0}, ${r.poolSources.wiki || 0}`;
    const pb = `${r.poolBuckets.natural || 0}, ${r.poolBuckets.enriched || 0}, ${r.poolBuckets.hard_neg || 0}`;
    lines.push(
      `| \`${r.lang}\` | ${r.evalType} | ${r.valCount} | ${r.testCount} | ${r.parsemeTrainKept} | ${r.parsemeExcluded} | ${r.droppedExact} and ${r.droppedNgram} | ${r.poolTotal} | ${ps} | ${pb} | ${r.pilotTotal} |`,
    );
  }
  lines.push(``);
  lines.push(`## Verified commercial-safe sources`);
  lines.push(``);
  lines.push(
    `Languages draw from Tatoeba (\`CC BY 2.0 FR\`), Universal Dependencies, and Wikimedia Wikipedia \`20231101\` (\`CC BY-SA 4.0\`) where available without HTTP 429 rate limiting. Exact per-language source counts appear above. No \`CC BY-NC\`, \`CC BY-NC-SA\`, or GPL treebanks are included.`,
  );
  lines.push(``);
  lines.push(`| Lang | UD treebanks | PARSEME filter |`);
  lines.push(`| --- | --- | --- |`);
  for (const r of summaryRows) {
    const pf = CORPUS_REGISTRY[r.lang].parseme ? CORPUS_REGISTRY[r.lang].parseme.textLicense : 'none';
    lines.push(`| \`${r.lang}\` | ${r.udList} | ${pf} |`);
  }
  lines.push(``);
  lines.push(`## Explicitly excluded corpora`);
  lines.push(``);
  lines.push(
    `- \`UD_English-GUM\`, \`UD_English-LinES\`, and PARSEME English numeric LinES rows (\`CC BY-NC-SA 4.0\`).`,
  );
  lines.push(`- \`UD_French-ParTUT\` and PARSEME French \`fr-ud\` rows (\`CC BY-NC-SA 4.0\`).`);
  lines.push(
    `- \`UD_Italian-ISDT\`, \`UD_Italian-PoSTWITA\`, \`UD_Italian-VIT\`, and \`UD_Italian-ParTUT\` (\`CC BY-NC-SA\`).`,
  );
  lines.push(`- \`UD_Dutch-LassySmall\` (its license file links to \`by-nc-sa/4.0\`).`);
  lines.push(`- \`UD_Polish-PDB\` (\`CC BY-NC-SA 4.0\`) and \`UD_Polish-LFG\` (\`GNU GPL 3.0\`).`);
  lines.push(`- \`UD_Swedish-LinES\` (\`CC BY-NC-SA 4.0\`).`);
  lines.push(`- \`UD_Russian-SynTagRus\` (\`CC BY-NC-SA 4.0\`).`);
  lines.push(`- \`UD_Ukrainian-IU\` (\`CC BY-NC-SA 4.0\`).`);
  lines.push(``);

  await writeFile(REPORT_PATH, lines.join('\n'), 'utf8');
  console.log(`\nWrote ${REPORT_PATH} | Total pilot sentences: ${pilotAll.length}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
