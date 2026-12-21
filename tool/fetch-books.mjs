#!/usr/bin/env node
// Fetches 2-3 public-domain narrative books per language (Project Gutenberg + optional Wikisource
// or local extra JSON/TXT fallback), cleans boilerplate, and samples evenly spaced sentences into
// data/books/sentences/<lang>.json for real-book threshold calibration.
//
// Usage: node tool/fetch-books.mjs [--langs en,es,...] [--per-lang 1000] [--extra-dir <dir>]

import { existsSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { tokenizeSurface } from '../src/align.mjs';
import { APP_LANGUAGES, CORPUS_REGISTRY } from '../src/languages.mjs';
import { isCleanSentence } from '../src/miners.mjs';

const TOOL_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(TOOL_DIR, '..');
const RAW_DIR = path.join(REPO_ROOT, 'data', 'books', 'raw');
const OUT_DIR = path.join(REPO_ROOT, 'data', 'books', 'sentences');
const USER_AGENT = 'contauri-fixed-phrase-detector/1.0 (+https://github.com/Contauri/fixed-phrase-detector)';

// Public-domain narrative prose from Project Gutenberg (novels and short stories).
const GUTENBERG_BOOKS = {
  en: [
    { id: 2554, title: 'Crime and Punishment' },
    { id: 1661, title: 'The Adventures of Sherlock Holmes' },
    { id: 1342, title: 'Pride and Prejudice' },
  ],
  es: [
    { id: 15725, title: 'Doña Perfecta' },
    { id: 2000, title: 'Don Quijote' },
  ],
  ca: [
    { id: 56856, title: "L'auca del senyor Esteve" },
    { id: 27142, title: "Contes d'Andersen" },
  ],
  fr: [
    { id: 17489, title: 'Les Misérables Tome I' },
    { id: 17989, title: 'Le Comte de Monte-Cristo Tome I' },
  ],
  de: [
    { id: 22367, title: 'Die Verwandlung' },
    { id: 5323, title: 'Effi Briest' },
  ],
  it: [
    { id: 52484, title: 'Le avventure di Pinocchio' },
    { id: 45334, title: 'I promessi sposi' },
  ],
  pt: [
    { id: 55752, title: 'Dom Casmurro' },
    { id: 54829, title: 'Memórias Póstumas de Brás Cubas' },
  ],
  nl: [
    { id: 23083, title: 'Majoor Frans' },
    { id: 26299, title: 'Onder Moeders Vleugels' },
  ],
  pl: [
    { id: 34079, title: "Tajemnica Baskerville'ów" },
    { id: 8119, title: 'Sklepy cynamonowe' },
  ],
  sv: [
    { id: 9827, title: 'De vandrande djäknarne' },
    { id: 13371, title: 'Folkungaträdet' },
  ],
  ru: [
    { id: 19681, title: 'Детство' },
    { id: 21186, title: 'Записки из подполья' },
  ],
  uk: [],
};

// Ukrainian prose index pages on Wikisource (chapters are fetched politely with a delay).
const WIKISOURCE_UK_PAGES = [
  'Intermezzo (Коцюбинський)',
  'На камені (Коцюбинський)',
  "Кайдашева сім'я",
];

function parseArgs(argv) {
  const args = { langs: [...APP_LANGUAGES], perLang: 1000, extraDir: null };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--langs' && argv[i + 1]) args.langs = argv[++i].split(',').map((s) => s.trim());
    else if (argv[i] === '--per-lang' && argv[i + 1]) args.perLang = Number(argv[++i]);
    else if (argv[i] === '--extra-dir' && argv[i + 1]) args.extraDir = path.resolve(argv[++i]);
  }
  return args;
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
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
    // Reject table-of-contents lines, stage headings, or mostly uppercase blocks.
    const letters = para.match(/\p{L}/gu) || [];
    const upper = para.match(/\p{Lu}/gu) || [];
    if (letters.length === 0 || upper.length / letters.length > 0.35) continue;
    if (/\.{4,}|_{3,}|\[Illustration/i.test(para)) continue;

    // Split on sentence-ending punctuation followed by whitespace and an uppercase/quote start.
    const parts = para.split(/(?<=[.!?…»"”])\s+(?=[A-ZÀ-ŽА-ЯЁІЇЄҐ«"“—–\-])/u);
    for (const rawSent of parts) {
      const s = rawSent.replace(/^["“«—–\-\s]+/, '').trim();
      if (s.length < 24 || s.length > 260) continue;
      // Skip common abbreviation false splits.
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
  // Skip the very first and last 3% to avoid front-matter/index noise.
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

function stripHtml(html) {
  return html
    .replace(/<script[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style[\s\S]*?<\/style>/gi, ' ')
    .replace(/<sup[\s\S]*?<\/sup>/gi, ' ')
    .replace(/<\/?(?:p|div|br|h\d|li)[^>]*>/gi, '\n\n')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/g, ' ')
    .replace(/&quot;/g, '"')
    .replace(/&amp;/g, '&')
    .replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)))
    .replace(/[ \t]+/g, ' ');
}

async function fetchUkWikisourceSentences() {
  const collected = [];
  for (const title of WIKISOURCE_UK_PAGES) {
    try {
      const slug = title.replace(/[^a-zA-Z0-9\u0400-\u04FF]+/g, '_');
      const cachePath = path.join(RAW_DIR, 'uk', `${slug}.json`);
      const url = `https://uk.wikisource.org/w/api.php?action=parse&page=${encodeURIComponent(title)}&prop=text&format=json`;
      const existed = existsSync(cachePath);
      const raw = await fetchCached(url, cachePath);
      if (!existed) await sleep(800);
      const parsed = JSON.parse(raw);
      const html = parsed.parse?.text?.['*'] || '';
      const text = stripHtml(html);
      for (const s of extractSentencesFromProse('uk', text)) {
        collected.push({ book: `wikisource:${title}`, text: s });
      }
      // Follow subpage chapter links if the page is a book index.
      const subLinks = [...new Set([...html.matchAll(/href="\/wiki\/([^"#]+)"/g)].map((m) => decodeURIComponent(m[1])))]
        .filter((l) => l.startsWith(`${title.replace(/ /g, '_')}/`))
        .slice(0, 8);
      for (const sub of subLinks) {
        const subSlug = sub.replace(/[^a-zA-Z0-9\u0400-\u04FF]+/g, '_').slice(0, 80);
        const subCache = path.join(RAW_DIR, 'uk', `${subSlug}.json`);
        const subExisted = existsSync(subCache);
        const subUrl = `https://uk.wikisource.org/w/api.php?action=parse&page=${encodeURIComponent(sub)}&prop=text&format=json`;
        try {
          const subRaw = await fetchCached(subUrl, subCache);
          if (!subExisted) await sleep(800);
          const subHtml = JSON.parse(subRaw).parse?.text?.['*'] || '';
          for (const s of extractSentencesFromProse('uk', stripHtml(subHtml))) {
            collected.push({ book: `wikisource:${title}`, text: s });
          }
        } catch (err) {
          console.warn(`  uk subpage skip ${sub}: ${err.message}`);
        }
      }
    } catch (err) {
      console.warn(`  uk Wikisource skip ${title}: ${err.message}`);
    }
  }
  return collected;
}

async function loadExtraSentences(lang, extraDir) {
  if (!extraDir) return [];
  const jsonlPath = path.join(extraDir, `${lang}.jsonl`);
  const jsonPath = path.join(extraDir, `${lang}.json`);
  const txtPath = path.join(extraDir, `${lang}.txt`);
  if (existsSync(jsonlPath)) {
    const lines = (await readFile(jsonlPath, 'utf8')).split('\n').filter(Boolean);
    const out = [];
    for (const line of lines) {
      try {
        const r = JSON.parse(line);
        if (typeof r?.text === 'string' && (!r.source || !String(r.source).startsWith('parseme'))) {
          out.push({ book: r.source || `extra:${lang}`, text: r.text });
        }
      } catch {
        // skip malformed line
      }
    }
    return out;
  }
  if (existsSync(jsonPath)) {
    const raw = JSON.parse(await readFile(jsonPath, 'utf8'));
    const rows = Array.isArray(raw) ? raw : raw.rows || [];
    return rows
      .filter((r) => typeof r?.text === 'string' && (!r.source || !String(r.source).startsWith('parseme')))
      .map((r) => ({ book: r.source || `extra:${lang}`, text: r.text }));
  }
  if (existsSync(txtPath)) {
    const text = await readFile(txtPath, 'utf8');
    return extractSentencesFromProse(lang, text).map((t) => ({ book: `extra:${lang}.txt`, text: t }));
  }
  return [];
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  await mkdir(OUT_DIR, { recursive: true });
  const summary = [];

  for (const lang of args.langs) {
    if (!APP_LANGUAGES.includes(lang)) {
      console.warn(`Skipping unknown lang: ${lang}`);
      continue;
    }
    const perBook = [];
    const books = GUTENBERG_BOOKS[lang] || [];
    const quota = books.length > 0 ? Math.ceil(args.perLang / books.length) : 0;

    for (const book of books) {
      try {
        const cachePath = path.join(RAW_DIR, lang, `pg${book.id}.txt`);
        const url = `https://www.gutenberg.org/cache/epub/${book.id}/pg${book.id}.txt`;
        const raw = await fetchCached(url, cachePath);
        const sents = extractSentencesFromProse(lang, stripGutenbergBoilerplate(raw));
        const sampled = evenlySample(sents, quota);
        for (const text of sampled) perBook.push({ book: `${book.title} (PG#${book.id})`, text });
        console.log(`  ${lang}: ${book.title} (PG#${book.id}) -> ${sampled.length} / ${sents.length} sentences`);
      } catch (err) {
        console.warn(`  ${lang}: failed ${book.title} (PG#${book.id}): ${err.message}`);
      }
    }

    if (lang === 'uk' && perBook.length < args.perLang) {
      const ws = await fetchUkWikisourceSentences();
      console.log(`  uk: Wikisource -> ${ws.length} sentences`);
      perBook.push(...ws);
    }

    if (perBook.length < args.perLang && args.extraDir) {
      const extra = await loadExtraSentences(lang, args.extraDir);
      const sampledExtra = evenlySample(extra, args.perLang - perBook.length);
      if (sampledExtra.length > 0) {
        console.log(`  ${lang}: extra fallback -> ${sampledExtra.length} / ${extra.length} sentences`);
        perBook.push(...sampledExtra);
      }
    }

    const deduped = [];
    const seen = new Set();
    for (const row of perBook) {
      const k = row.text.toLowerCase();
      if (seen.has(k)) continue;
      seen.add(k);
      deduped.push(row);
    }
    const finalRows = evenlySample(deduped, args.perLang).map((row, idx) => ({
      id: `${lang}-${String(idx + 1).padStart(4, '0')}`,
      lang,
      book: row.book,
      text: row.text,
    }));
    await writeFile(path.join(OUT_DIR, `${lang}.json`), JSON.stringify(finalRows, null, 2) + '\n', 'utf8');
    const bookNames = [...new Set(finalRows.map((r) => r.book))];
    summary.push({ lang, count: finalRows.length, sources: bookNames.length });
    console.log(`=> ${lang}: wrote ${finalRows.length} sentences from ${bookNames.length} source(s)`);
  }

  console.log('\nSummary:', JSON.stringify(summary));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
