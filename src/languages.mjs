// Commercial-safe corpus registry for the 12 Contauri AppLanguages.

export const APP_LANGUAGES = ['en', 'es', 'ca', 'fr', 'de', 'it', 'pt', 'nl', 'pl', 'sv', 'ru', 'uk'];

export const ALLOWED_LICENSES = new Set([
  'CC BY 2.0 FR',
  'CC BY 4.0',
  'CC BY-SA 3.0',
  'CC BY-SA 4.0',
  'LGPL-LR',
  'CC0 1.0',
]);

export const PARSEME_RAW_BASE = 'https://gitlab.com/parseme/sharedtask-data/-/raw/master';

export const CORPUS_REGISTRY = {
  en: {
    iso3: 'eng',
    script: 'latin',
    tatoebaUrl: 'https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences.tsv.bz2',
    tatoebaLicense: 'CC BY 2.0 FR',
    wikiConfig: '20231101.en',
    wikiLicense: 'CC BY-SA 4.0',
    udRepos: [{ repo: 'UD_English-EWT', license: 'CC BY-SA 4.0', maxFiles: 3 }],
    parseme: {
      version: '1.1',
      license: 'CC BY 4.0',
      textLicense: 'CC BY-SA 4.0 and CC BY-SA 3.0 (EWT and PUD only; LinES NC excluded)',
      evalFiles: [{ split: 'test', path: '1.1/EN/test.cupt' }],
      trainFiles: [{ split: 'train', path: '1.1/EN/train.cupt' }],
      filter: 'en_ewt_pud_only',
    },
  },
  es: {
    iso3: 'spa',
    script: 'latin',
    tatoebaUrl: 'https://downloads.tatoeba.org/exports/per_language/spa/spa_sentences.tsv.bz2',
    tatoebaLicense: 'CC BY 2.0 FR',
    wikiConfig: '20231101.es',
    wikiLicense: 'CC BY-SA 4.0',
    udRepos: [
      { repo: 'UD_Spanish-AnCora', license: 'CC BY 4.0', maxFiles: 3 },
      { repo: 'UD_Spanish-GSD', license: 'CC BY-SA 4.0', maxFiles: 3 },
    ],
    parseme: null,
  },
  ca: {
    iso3: 'cat',
    script: 'latin',
    tatoebaUrl: 'https://downloads.tatoeba.org/exports/per_language/cat/cat_sentences.tsv.bz2',
    tatoebaLicense: 'CC BY 2.0 FR',
    wikiConfig: '20231101.ca',
    wikiLicense: 'CC BY-SA 4.0',
    udRepos: [{ repo: 'UD_Catalan-AnCora', license: 'CC BY 4.0', maxFiles: 3 }],
    parseme: null,
  },
  fr: {
    iso3: 'fra',
    script: 'latin',
    tatoebaUrl: 'https://downloads.tatoeba.org/exports/per_language/fra/fra_sentences.tsv.bz2',
    tatoebaLicense: 'CC BY 2.0 FR',
    wikiConfig: '20231101.fr',
    wikiLicense: 'CC BY-SA 4.0',
    udRepos: [
      { repo: 'UD_French-GSD', license: 'CC BY-SA 4.0', maxFiles: 3 },
      { repo: 'UD_French-Rhapsodie', license: 'CC BY-SA 4.0', maxFiles: 3 },
    ],
    parseme: {
      version: '2.0',
      license: 'CC BY 4.0',
      textLicense: 'LGPL-LR (Sequoia) and CC BY 4.0 (SELEXINI); fr-ud excluded',
      evalFiles: [{ split: 'dev', path: '2.0/subtask1/FR/dev.cupt' }],
      trainFiles: [{ split: 'train', path: '2.0/subtask1/FR/train.cupt' }],
      filter: 'fr_no_ud',
    },
  },
  de: {
    iso3: 'deu',
    script: 'latin',
    tatoebaUrl: 'https://downloads.tatoeba.org/exports/per_language/deu/deu_sentences.tsv.bz2',
    tatoebaLicense: 'CC BY 2.0 FR',
    wikiConfig: '20231101.de',
    wikiLicense: 'CC BY-SA 4.0',
    udRepos: [
      { repo: 'UD_German-GSD', license: 'CC BY-SA 4.0', maxFiles: 3 },
      { repo: 'UD_German-HDT', license: 'CC BY-SA 4.0', maxFiles: 2 },
    ],
    parseme: null,
  },
  it: {
    iso3: 'ita',
    script: 'latin',
    tatoebaUrl: 'https://downloads.tatoeba.org/exports/per_language/ita/ita_sentences.tsv.bz2',
    tatoebaLicense: 'CC BY 2.0 FR',
    wikiConfig: '20231101.it',
    wikiLicense: 'CC BY-SA 4.0',
    udRepos: [
      { repo: 'UD_Italian-ParlaMint', license: 'CC BY-SA 4.0', maxFiles: 3 },
      { repo: 'UD_Italian-PUD', license: 'CC BY-SA 3.0', maxFiles: 3 },
      { repo: 'UD_Italian-MarkIT', license: 'CC BY 4.0', maxFiles: 3 },
    ],
    parseme: null,
  },
  pt: {
    iso3: 'por',
    script: 'latin',
    tatoebaUrl: 'https://downloads.tatoeba.org/exports/per_language/por/por_sentences.tsv.bz2',
    tatoebaLicense: 'CC BY 2.0 FR',
    wikiConfig: '20231101.pt',
    wikiLicense: 'CC BY-SA 4.0',
    udRepos: [
      { repo: 'UD_Portuguese-Bosque', license: 'CC BY-SA 4.0', maxFiles: 3 },
      { repo: 'UD_Portuguese-GSD', license: 'CC BY-SA 4.0', maxFiles: 3 },
      { repo: 'UD_Portuguese-Porttinari', license: 'CC BY 4.0', maxFiles: 3 },
    ],
    parseme: {
      version: '2.0',
      license: 'CC BY 4.0',
      textLicense: 'CC BY 4.0 (PARSEME 2.0 PT)',
      evalFiles: [{ split: 'dev', path: '2.0/subtask1/PT/dev.cupt' }],
      trainFiles: [{ split: 'train', path: '2.0/subtask1/PT/train.cupt' }],
      filter: 'none',
    },
  },
  nl: {
    iso3: 'nld',
    script: 'latin',
    tatoebaUrl: 'https://downloads.tatoeba.org/exports/per_language/nld/nld_sentences.tsv.bz2',
    tatoebaLicense: 'CC BY 2.0 FR',
    wikiConfig: '20231101.nl',
    wikiLicense: 'CC BY-SA 4.0',
    // UD_Dutch-LassySmall is excluded because its LICENSE.txt links to by-nc-sa/4.0.
    udRepos: [{ repo: 'UD_Dutch-Alpino', license: 'CC BY-SA 4.0', maxFiles: 3 }],
    parseme: {
      version: '2.0',
      license: 'CC BY 4.0',
      textLicense: 'CC BY-SA 4.0 (UD_Dutch-Alpino; any Lassy mention excluded)',
      evalFiles: [{ split: 'dev', path: '2.0/subtask1/NL/dev.cupt' }],
      trainFiles: [{ split: 'train', path: '2.0/subtask1/NL/train.cupt' }],
      filter: 'nl_no_lassy',
    },
  },
  pl: {
    iso3: 'pol',
    script: 'latin',
    tatoebaUrl: 'https://downloads.tatoeba.org/exports/per_language/pol/pol_sentences.tsv.bz2',
    tatoebaLicense: 'CC BY 2.0 FR',
    wikiConfig: '20231101.pl',
    wikiLicense: 'CC BY-SA 4.0',
    // UD_Polish-PDB (CC BY-NC-SA 4.0) and UD_Polish-LFG (GPL 3.0) are excluded.
    udRepos: [{ repo: 'UD_Polish-PUD', license: 'CC BY-SA 4.0', maxFiles: 3 }],
    parseme: null,
  },
  sv: {
    iso3: 'swe',
    script: 'latin',
    tatoebaUrl: 'https://downloads.tatoeba.org/exports/per_language/swe/swe_sentences.tsv.bz2',
    tatoebaLicense: 'CC BY 2.0 FR',
    wikiConfig: '20231101.sv',
    wikiLicense: 'CC BY-SA 4.0',
    // UD_Swedish-LinES (CC BY-NC-SA 4.0) is excluded.
    udRepos: [
      { repo: 'UD_Swedish-Talbanken', license: 'CC BY-SA 4.0', maxFiles: 3 },
      { repo: 'UD_Swedish-PUD', license: 'CC BY-SA 4.0', maxFiles: 3 },
    ],
    parseme: {
      version: '2.0',
      license: 'CC BY 4.0',
      textLicense: 'CC BY-SA 4.0 (Talbanken and PUD; LinES NC excluded)',
      evalFiles: [{ split: 'dev', path: '2.0/subtask1/SV/dev.cupt' }],
      trainFiles: [{ split: 'train', path: '2.0/subtask1/SV/train.cupt' }],
      filter: 'sv_no_lines',
    },
  },
  ru: {
    iso3: 'rus',
    script: 'cyrillic',
    tatoebaUrl: 'https://downloads.tatoeba.org/exports/per_language/rus/rus_sentences.tsv.bz2',
    tatoebaLicense: 'CC BY 2.0 FR',
    wikiConfig: '20231101.ru',
    wikiLicense: 'CC BY-SA 4.0',
    // UD_Russian-SynTagRus (CC BY-NC-SA 4.0) is excluded.
    udRepos: [
      { repo: 'UD_Russian-Taiga', license: 'CC BY-SA 4.0', maxFiles: 3 },
      { repo: 'UD_Russian-GSD', license: 'CC BY-SA 4.0', maxFiles: 3 },
    ],
    parseme: null,
  },
  uk: {
    iso3: 'ukr',
    script: 'cyrillic',
    tatoebaUrl: 'https://downloads.tatoeba.org/exports/per_language/ukr/ukr_sentences.tsv.bz2',
    tatoebaLicense: 'CC BY 2.0 FR',
    wikiConfig: '20231101.uk',
    wikiLicense: 'CC BY-SA 4.0',
    // UD_Ukrainian-IU (CC BY-NC-SA 4.0) is excluded.
    udRepos: [
      { repo: 'UD_Ukrainian-ParlaMint', license: 'CC BY-SA 4.0', maxFiles: 3 },
      { repo: 'UD_Ukrainian-PUD', license: 'CC BY-SA 4.0', maxFiles: 3 },
    ],
    parseme: null,
  },
};

function checkLicenseField(label, license) {
  if (!license || !ALLOWED_LICENSES.has(license)) {
    throw new Error(`Disallowed or unlisted license for ${label}: ${String(license)}`);
  }
  if (/\bNC\b|non[- ]?commercial|\bGPL\b/i.test(license)) {
    throw new Error(`Non-commercial or GPL license rejected for ${label}: ${license}`);
  }
}

export function assertCommercialSafeRegistry(registry = CORPUS_REGISTRY) {
  for (const lang of APP_LANGUAGES) {
    const entry = registry[lang];
    if (!entry) throw new Error(`Missing language in CORPUS_REGISTRY: ${lang}`);
    checkLicenseField(`${lang}.tatoeba`, entry.tatoebaLicense);
    checkLicenseField(`${lang}.wiki`, entry.wikiLicense);
    for (const ud of entry.udRepos) {
      checkLicenseField(`${lang}.${ud.repo}`, ud.license);
    }
    if (entry.parseme) {
      checkLicenseField(`${lang}.parseme`, entry.parseme.license);
    }
  }
  // Reject unexpected extra entries carrying disallowed licenses.
  for (const [lang, entry] of Object.entries(registry)) {
    if (!APP_LANGUAGES.includes(lang)) {
      throw new Error(`Unexpected language key in CORPUS_REGISTRY: ${lang}`);
    }
    checkLicenseField(`${lang}.tatoeba`, entry.tatoebaLicense);
    checkLicenseField(`${lang}.wiki`, entry.wikiLicense);
    for (const ud of entry.udRepos) {
      checkLicenseField(`${lang}.${ud.repo}`, ud.license);
    }
    if (entry.parseme) {
      checkLicenseField(`${lang}.parseme`, entry.parseme.license);
    }
  }
}

export function passesParsemeProvenanceFilter(filterName, sentId, sourceSentId) {
  const sId = String(sentId || '');
  const src = String(sourceSentId || '');
  const combined = `${sId} ${src}`.toLowerCase();
  if (filterName === 'none') return true;
  if (filterName === 'fr_no_ud') {
    if (!sId && !src) return false;
    return !combined.includes('fr-ud');
  }
  if (filterName === 'nl_no_lassy') {
    return !combined.includes('lassy');
  }
  if (filterName === 'sv_no_lines') {
    return !combined.includes('lines');
  }
  if (filterName === 'en_ewt_pud_only') {
    // Keep only EWT web/email/answers/newsgroup/reviews and PUD IDs; drop numeric LinES NC IDs.
    return /(?:answers|email|newsgroup|reviews|weblog)-|\b(?:n0|w0)\d{4,}/i.test(combined);
  }
  throw new Error(`Unknown PARSEME filter: ${filterName}`);
}
