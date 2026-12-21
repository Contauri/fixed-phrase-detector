#!/usr/bin/env node
// Fetches distinct public-domain novels (zero overlap with tool/fetch-books.mjs) plus unused
// pool sentences for Student v4 training, strictly excluding all eval splits, the frozen
// real-book benchmark (data/books/sentences), and exact hashes already in v3-train.jsonl.
//
// Usage:
//   node tool/fetch-v4-train-books.mjs --artifacts-dir <dir> [--per-lang 5000] [--langs en,es,...]

import { existsSync } from 'node:fs';
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  filterAgainstEval,
  fiveGramSignatures,
  sentenceHash,
  tokenizeSurface,
} from '../src/align.mjs';
import { APP_LANGUAGES, CORPUS_REGISTRY } from '../src/languages.mjs';
import { isCleanSentence } from '../src/miners.mjs';

const TOOL_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(TOOL_DIR, '..');
const USER_AGENT =
  'contauri-fixed-phrase-detector/1.0 (+https://github.com/Contauri/fixed-phrase-detector)';

// OPDS-verified Gutenberg book IDs with zero overlap with tool/fetch-books.mjs.
const EXPECTED_GUTENBERG_LANG = {
  en: 'English',
  es: 'Spanish',
  ca: 'Catalan',
  fr: 'French',
  de: 'German',
  it: 'Italian',
  pt: 'Portuguese',
  nl: 'Dutch',
  pl: 'Polish',
  sv: 'Swedish',
  ru: 'Russian',
  uk: 'Ukrainian',
};

const BOILERPLATE_SENT_RE =
  /Produced by|Transcriber's Note|Project Gutenberg|Distributed Proofreaders|Schreibweise und Interpunktion|Google Book Search|Índice de nombres|=[^=]+=/i;

const V4_GUTENBERG_BOOKS = {
  en: [
    { id: 11, title: "Alice's Adventures in Wonderland" },
    { id: 84, title: 'Frankenstein' },
    { id: 174, title: 'The Picture of Dorian Gray' },
    { id: 1400, title: 'Great Expectations' },
    { id: 768, title: 'Wuthering Heights' },
  ],
  es: [
    { id: 17013, title: 'Fortunata y Jacinta' },
    { id: 49836, title: 'Niebla' },
    { id: 60464, title: 'El árbol de la ciencia' },
    { id: 24536, title: 'Los cuatro jinetes del apocalipsis' },
    { id: 29506, title: 'El sombrero de tres picos' },
  ],
  ca: [
    { id: 30890, title: 'Les Aventures De Tom Sawyer' },
    { id: 72856, title: "L'escanya-pobres" },
    { id: 17219, title: "La creació d'Eva i altres contes" },
    { id: 20658, title: 'En Pere i altres contes' },
    { id: 76026, title: 'Lo rondallayre' },
  ],
  fr: [
    { id: 14155, title: 'Madame Bovary' },
    { id: 14287, title: "L'île mystérieuse" },
    { id: 5097, title: 'Vingt mille lieues sous les mers' },
    { id: 799, title: 'De la terre à la lune' },
  ],
  de: [
    { id: 2407, title: 'Die Leiden des jungen Werther' },
    { id: 34811, title: 'Buddenbrooks' },
    { id: 23313, title: 'Tonio Kröger' },
    { id: 7205, title: 'Also sprach Zarathustra' },
  ],
  it: [
    { id: 65391, title: 'Il Conte di Monte-Cristo' },
    { id: 38720, title: "L'amore che torna" },
    { id: 45698, title: 'Al di là' },
    { id: 34983, title: 'I divoratori' },
    { id: 39337, title: 'La vita comincia domani' },
  ],
  pt: [
    { id: 55682, title: 'Quincas Borba' },
    { id: 40409, title: 'Os Maias' },
    { id: 69187, title: 'O Cortiço' },
    { id: 67740, title: 'Iracema' },
    { id: 57001, title: 'Papeis Avulsos' },
  ],
  nl: [
    { id: 11024, title: 'Max Havelaar' },
    { id: 19563, title: 'Eline Vere' },
    { id: 25946, title: 'Gevoel en verstand' },
    { id: 28068, title: 'Het ivoren aapje' },
  ],
  pl: [
    { id: 28014, title: 'Jeden miesiąc życia: utwory prozą' },
    { id: 6000, title: 'Ironia Pozorów' },
    { id: 17473, title: 'Przyjaciel Dziatek' },
  ],
  sv: [
    { id: 30078, title: 'Hemsöborna' },
    { id: 57052, title: 'Röda rummet' },
    { id: 10117, title: 'Den siste Atenaren' },
    { id: 51440, title: 'Valda Berättelser' },
    { id: 65580, title: 'Carl Svenske' },
  ],
  ru: [],
  uk: [],
};

function parseArgs(argv) {
  const args = {
    artifactsDir: REPO_ROOT,
    perLang: 5000,
    langs: [...APP_LANGUAGES],
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--artifacts-dir' && argv[i + 1]) args.artifactsDir = path.resolve(argv[++i]);
    else if (argv[i] === '--per-lang' && argv[i + 1]) args.perLang = Number(argv[++i]);
    else if (argv[i] === '--langs' && argv[i + 1]) args.langs = argv[++i].split(',').map((s) => s.trim());
  }
  return args;
}

async function fetchCached(url, cachePath) {
  if (existsSync(cachePath)) return readFile(cachePath, 'utf8');
  await mkdir(path.dirname(cachePath), { recursive: true });
  const res = await fetch(url, {
    headers: { 'User-Agent': USER_AGENT },
    signal: AbortSignal.timeout(30_000),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
  const text = await res.text();
  await writeFile(cachePath, text, 'utf8');
  return text;
}

function verifyGutenbergLanguage(raw, lang) {
  const expected = EXPECTED_GUTENBERG_LANG[lang];
  const head = raw.slice(0, 4000);
  const match = head.match(/^Language:\s*(.+)$/m);
  const actual = match ? match[1].trim() : '';
  if (!actual || actual.toLowerCase() !== expected.toLowerCase()) {
    throw new Error(`Language header mismatch: expected "${expected}", got "${actual || 'missing'}"`);
  }
}

function stripGutenbergBoilerplate(raw) {
  let text = raw.replace(/\r\n/g, '\n');
  const startMatch = /\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*/i.exec(text);
  if (startMatch) text = text.slice(startMatch.index + startMatch[0].length);
  const endMatch = /\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*/i.exec(text);
  if (endMatch) text = text.slice(0, endMatch.index);
  return text;
}

function extractSentencesFromProse(lang, rawText) {
  const script = CORPUS_REGISTRY[lang].script;
  const paragraphs = rawText
    .replace(/\r\n/g, '\n')
    .split(/\n{2,}/)
    .map((p) => p.replace(/[ \t]*\n[ \t]*/g, ' ').replace(/\s+/g, ' ').trim())
    .filter((p) => p.length >= 25 && !p.startsWith('CHAPTER ') && !p.startsWith('CAPÍTULO '));

  const seen = new Set();
  const out = [];
  for (const para of paragraphs) {
    const letters = para.match(/\p{L}/gu) || [];
    const upper = para.match(/\p{Lu}/gu) || [];
    if (letters.length === 0 || upper.length / letters.length > 0.35) continue;
    if (/\.{4,}|_{3,}|\[Illustration/i.test(para)) continue;

    const parts = para.split(/(?<=[.!?…»"”])\s+(?=[A-ZÀ-ŽА-ЯЁІЇЄҐ«"“—–\-])/u);
    for (const rawSent of parts) {
      const s = rawSent.replace(/^["“«—–\-\s]+/, '').trim();
      if (s.length < 24 || s.length > 260) continue;
      if (BOILERPLATE_SENT_RE.test(s) || /_[^_]+_/.test(s)) continue;
      if (/\b(?:Mr|Mrs|Ms|Dr|Sr|Sra|Prof|St)\.$/.test(s)) continue;
      const tokens = tokenizeSurface(s);
      const wordCount = tokens.filter((t) => !t.isPunct).length;
      if (wordCount < 6 || wordCount > 36) continue;
      if (!isCleanSentence(lang, s, tokens, script)) continue;
      const key = s.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(s);
    }
  }
  return out;
}

function evenlySample(items, limit) {
  if (items.length <= limit) return items;
  const lo = Math.floor(items.length * 0.03);
  const hi = Math.max(lo + limit, Math.floor(items.length * 0.97));
  const pool = items.slice(lo, hi);
  if (pool.length <= limit) return pool;
  const out = [];
  for (let i = 0; i < limit; i++) {
    const idx = Math.floor((i * (pool.length - 1)) / Math.max(1, limit - 1));
    out.push(pool[idx]);
  }
  return out;
}

function addSentenceToEvalIndex(text, evalHashes, evalNgrams) {
  if (typeof text !== 'string' || !text.trim()) return;
  evalHashes.add(sentenceHash(text));
  for (const sig of fiveGramSignatures(tokenizeSurface(text))) evalNgrams.add(sig);
}

async function buildEvalIndexForLang(lang, artifactsDir) {
  const evalHashes = new Set();
  const evalNgrams = new Set();

  // 1. Frozen real-book benchmark sentences.
  const bookBenchPath = path.join(REPO_ROOT, 'data', 'books', 'sentences', `${lang}.json`);
  if (existsSync(bookBenchPath)) {
    const rows = JSON.parse(await readFile(bookBenchPath, 'utf8'));
    for (const r of rows) addSentenceToEvalIndex(r.text, evalHashes, evalNgrams);
  }

  // 2. data/eval/*.json and data/eval-prelabelled/*.json matching this language.
  for (const sub of ['eval', 'eval-prelabelled']) {
    const dir = path.join(artifactsDir, 'data', sub);
    if (!existsSync(dir)) continue;
    for (const fname of await readdir(dir)) {
      if (!fname.endsWith('.json')) continue;
      if (fname !== `${lang}.json` && !fname.startsWith(`${lang}_`)) continue;
      const data = JSON.parse(await readFile(path.join(dir, fname), 'utf8'));
      for (const split of ['val', 'test']) {
        for (const r of data[split] || []) addSentenceToEvalIndex(r.text, evalHashes, evalNgrams);
      }
    }
  }
  return { evalHashes, evalNgrams };
}

async function loadV3TrainHashes(artifactsDir) {
  const hashes = new Set();
  const trainPath = path.join(artifactsDir, 'data', 'train', 'v3-train.jsonl');
  if (!existsSync(trainPath)) return hashes;
  const lines = (await readFile(trainPath, 'utf8')).split('\n').filter(Boolean);
  for (const line of lines) {
    try {
      const r = JSON.parse(line);
      if (Array.isArray(r.tokens)) hashes.add(sentenceHash(r.tokens.join(' ')));
      if (typeof r.text === 'string') hashes.add(sentenceHash(r.text));
    } catch {
      // skip malformed line
    }
  }
  return hashes;
}

async function loadPoolSentences(lang, artifactsDir) {
  const poolPath = path.join(artifactsDir, 'data', 'pool', `${lang}.jsonl`);
  if (!existsSync(poolPath)) return [];
  const lines = (await readFile(poolPath, 'utf8')).split('\n').filter(Boolean);
  const out = [];
  for (const line of lines) {
    try {
      const r = JSON.parse(line);
      if (typeof r?.text !== 'string') continue;
      if (r.source && String(r.source).startsWith('parseme')) continue;
      out.push({ source: `pool:${r.source || lang}`, text: r.text, isBook: false });
    } catch {
      // skip malformed line
    }
  }
  return out;
}

function dedupeAndFilter(items, trainHashes, evalHashes, evalNgrams, seenHashes) {
  const preFiltered = [];
  let droppedTrain = 0;
  for (const item of items) {
    const h = sentenceHash(item.text);
    if (seenHashes.has(h)) continue;
    if (trainHashes.has(h)) {
      droppedTrain++;
      continue;
    }
    seenHashes.add(h);
    preFiltered.push({ ...item, hash: h });
  }
  const { kept, droppedExact, droppedNgram } = filterAgainstEval(preFiltered, evalHashes, evalNgrams);
  return { kept, droppedTrain, droppedExact, droppedNgram };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const rawBookDir = path.join(args.artifactsDir, 'data', 'v4', 'raw_books');
  const outDir = path.join(args.artifactsDir, 'data', 'v4', 'raw_candidates');
  await mkdir(outDir, { recursive: true });

  console.log('Loading v3-train hashes for exact dedup...');
  const trainHashes = await loadV3TrainHashes(args.artifactsDir);
  console.log(`Loaded ${trainHashes.size} v3-train hashes.`);

  const summary = [];
  for (const lang of args.langs) {
    if (!APP_LANGUAGES.includes(lang)) continue;
    const { evalHashes, evalNgrams } = await buildEvalIndexForLang(lang, args.artifactsDir);
    const seenHashes = new Set();

    const bookRaw = [];
    const books = V4_GUTENBERG_BOOKS[lang] || [];
    for (const book of books) {
      const cachePath = path.join(rawBookDir, lang, `pg${book.id}.txt`);
      const url = `https://www.gutenberg.org/cache/epub/${book.id}/pg${book.id}.txt`;
      try {
        const raw = await fetchCached(url, cachePath);
        verifyGutenbergLanguage(raw, lang);
        const sents = extractSentencesFromProse(lang, stripGutenbergBoilerplate(raw));
        console.log(`  ${lang}: PG#${book.id} (${book.title}) -> ${sents.length} raw sentences`);
        for (const text of sents) {
          bookRaw.push({ source: `gutenberg:pg${book.id}`, text, isBook: true });
        }
      } catch (err) {
        console.warn(`  ${lang}: skip PG#${book.id} (${book.title}): ${err.message}`);
      }
    }

    const bookRes = dedupeAndFilter(bookRaw, trainHashes, evalHashes, evalNgrams, seenHashes);
    const selectedBooks = evenlySample(bookRes.kept, args.perLang);

    const remaining = Math.max(0, args.perLang - selectedBooks.length);
    let selectedPool = [];
    let poolDropped = { train: 0, exact: 0, ngram: 0 };
    if (remaining > 0) {
      const poolRaw = await loadPoolSentences(lang, args.artifactsDir);
      const poolRes = dedupeAndFilter(poolRaw, trainHashes, evalHashes, evalNgrams, seenHashes);
      selectedPool = evenlySample(poolRes.kept, remaining);
      poolDropped = {
        train: poolRes.droppedTrain,
        exact: poolRes.droppedExact,
        ngram: poolRes.droppedNgram,
      };
    }

    const finalItems = [...selectedBooks, ...selectedPool].map((item, idx) => ({
      id: `${lang}-v4-${String(idx + 1).padStart(5, '0')}`,
      lang,
      source: item.source,
      text: item.text,
    }));
    await writeFile(path.join(outDir, `${lang}.json`), JSON.stringify(finalItems, null, 2) + '\n', 'utf8');

    const row = {
      lang,
      total: finalItems.length,
      books: selectedBooks.length,
      pool: selectedPool.length,
      dropped: {
        bookTrain: bookRes.droppedTrain,
        bookEvalExact: bookRes.droppedExact,
        bookEval5gram: bookRes.droppedNgram,
        poolTrain: poolDropped.train,
        poolEvalExact: poolDropped.exact,
        poolEval5gram: poolDropped.ngram,
      },
    };
    summary.push(row);
    console.log(
      `=> ${lang}: ${row.total} kept (books=${row.books}, pool=${row.pool}) | dropped train=${row.dropped.bookTrain + row.dropped.poolTrain} evalExact=${row.dropped.bookEvalExact + row.dropped.poolEvalExact} eval5g=${row.dropped.bookEval5gram + row.dropped.poolEval5gram}`,
    );
  }

  await writeFile(path.join(outDir, 'summary.json'), JSON.stringify(summary, null, 2) + '\n', 'utf8');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
