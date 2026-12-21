import test from 'node:test';
import assert from 'node:assert/strict';
import {
  APP_LANGUAGES,
  CORPUS_REGISTRY,
  assertCommercialSafeRegistry,
  passesParsemeProvenanceFilter,
} from './languages.mjs';
import {
  alignWordsToTokenIds,
  filterAgainstEval,
  fiveGramSignatures,
  sentenceHash,
  tokenizeSurface,
  validateAndAlign,
} from './align.mjs';
import { ALLOWED_TYPES, CALIBRATION_EXAMPLES, buildSystemPrompt } from './prompts.mjs';
import { classifyCandidate, isCleanSentence } from './miners.mjs';

test('CORPUS_REGISTRY covers all 12 AppLanguages with commercial-safe licenses', () => {
  assert.equal(APP_LANGUAGES.length, 12);
  assertCommercialSafeRegistry(CORPUS_REGISTRY);

  const badNc = structuredClone(CORPUS_REGISTRY);
  badNc.uk.udRepos.push({ repo: 'UD_Ukrainian-IU', license: 'CC BY-NC-SA 4.0', maxFiles: 1 });
  assert.throws(() => assertCommercialSafeRegistry(badNc), /Disallowed|Non-commercial/);

  const badGpl = structuredClone(CORPUS_REGISTRY);
  badGpl.pl.udRepos.push({ repo: 'UD_Polish-LFG', license: 'GNU GPL 3.0', maxFiles: 1 });
  assert.throws(() => assertCommercialSafeRegistry(badGpl), /Disallowed|GPL/);
});

test('passesParsemeProvenanceFilter drops NC subcorpora', () => {
  assert.equal(passesParsemeProvenanceFilter('en_ewt_pud_only', 'en-1', 'en-ewt weblog-juicy_1'), true);
  assert.equal(passesParsemeProvenanceFilter('en_ewt_pud_only', 'en-2', '. . n01001011'), true);
  assert.equal(passesParsemeProvenanceFilter('en_ewt_pud_only', 'en-3', '. . 2289'), false);
  assert.equal(passesParsemeProvenanceFilter('fr_no_ud', 'fr-1', 'fr-ud-train_100'), false);
  assert.equal(passesParsemeProvenanceFilter('fr_no_ud', 'fr-2', 'sequoia-12'), true);
  assert.equal(passesParsemeProvenanceFilter('fr_no_ud', '', ''), false);
  assert.equal(passesParsemeProvenanceFilter('nl_no_lassy', 'nl-1', 'lassy-wiki-10'), false);
  assert.equal(passesParsemeProvenanceFilter('sv_no_lines', 'sv-1', 'sv-lines-10'), false);
});

test('all 12 language calibration prompts round-trip cleanly through tokenizer and aligner', () => {
  for (const lang of APP_LANGUAGES) {
    const prompt = buildSystemPrompt(lang);
    assert.ok(prompt.length > 200, `prompt too short for ${lang}`);
    const examples = CALIBRATION_EXAMPLES[lang];
    assert.ok(Array.isArray(examples) && examples.length >= 6, `too few examples for ${lang}`);

    for (const ex of examples) {
      const tokens = tokenizeSurface(ex.sentence);
      const rawJson = JSON.stringify({ phrases: ex.expected });
      const res = validateAndAlign(rawJson, { tokens }, ALLOWED_TYPES);
      assert.equal(res.valid, true, `${lang} invalid JSON for "${ex.sentence}"`);
      assert.equal(res.parseError, null, `${lang} parse error for "${ex.sentence}"`);
      assert.equal(res.alignFailures, 0, `${lang} align failure for "${ex.sentence}" -> ${rawJson}`);
      assert.equal(res.invalidEntries, 0, `${lang} invalid entry for "${ex.sentence}"`);
      assert.equal(res.phrases.length, ex.expected.length, `${lang} count mismatch for "${ex.sentence}"`);
    }
  }
});

test('alignWordsToTokenIds handles discontinuous spans, repeated words, Catalan l·l, and Cyrillic', () => {
  const deToks = tokenizeSurface('Er ruft sie morgen früh an.');
  const deAligned = alignWordsToTokenIds(['ruft', 'an'], deToks);
  assert.ok(deAligned);
  assert.equal(deAligned.isDiscontinuous, true);
  assert.equal(deAligned.text, 'ruft an');

  // Repeated word picks smallest span.
  const repToks = tokenizeSurface('We saw the cat and then we broke the ice quickly.');
  const repAligned = alignWordsToTokenIds(['the', 'ice'], repToks);
  assert.ok(repAligned);
  assert.equal(repAligned.isDiscontinuous, false);
  assert.deepEqual(repAligned.tokens, [9, 10]);

  const caToks = tokenizeSurface('Em fa molta il·lusió venir.');
  const caAligned = alignWordsToTokenIds(['fa', 'il·lusió'], caToks);
  assert.ok(caAligned);
  assert.equal(caAligned.text, 'fa il·lusió');

  const ukToks = tokenizeSurface('Вони, зрештою, дійшли згоди.');
  const ukAligned = alignWordsToTokenIds(['дійшли', 'згоди'], ukToks);
  assert.ok(ukAligned);
  assert.equal(ukAligned.text, 'дійшли згоди');

  // Out-of-order or missing words fail cleanly.
  assert.equal(alignWordsToTokenIds(['an', 'ruft'], deToks), null);
  assert.equal(alignWordsToTokenIds(['ruft', 'nicht'], deToks), null);
});

test('alignWordsToTokenIds handles apostrophe clitics and single-slot multi-word strings', () => {
  const caToks = tokenizeSurface("traspàs de l'Agència Tributària.");
  const caAligned = alignWordsToTokenIds(['Agència', 'Tributària'], caToks);
  assert.ok(caAligned);
  assert.equal(caAligned.text, "l'Agència Tributària");

  const caSingle = tokenizeSurface('ballar el Divendres Sant.');
  const caSingleAligned = alignWordsToTokenIds(['Divendres Sant'], caSingle);
  assert.ok(caSingleAligned);
  assert.equal(caSingleAligned.text, 'Divendres Sant');

  const frToks = tokenizeSurface("Il s'agit de la plus grande.");
  const frAligned = alignWordsToTokenIds(["s'", 'agit', 'de'], frToks);
  assert.ok(frAligned);
  assert.equal(frAligned.text, "s'agit de");
  assert.equal(frAligned.isDiscontinuous, false);

  const itToks = tokenizeSurface("vita all'Associazione europea.");
  const itAligned = alignWordsToTokenIds(['Associazione', 'europea'], itToks);
  assert.ok(itAligned);
  assert.equal(itAligned.text, "all'Associazione europea");

  // Single surface token split across apostrophe must still be rejected.
  const frOne = tokenizeSurface("enfants d'abord dans");
  assert.equal(alignWordsToTokenIds(["d'", 'abord'], frOne), null);
});

test('filterAgainstEval drops exact normalized duplicates and 5-gram near-duplicates', () => {
  const evalText = 'The committee decided to break the ice before the final vote.';
  const evalTokens = tokenizeSurface(evalText);
  const evalHashes = new Set([sentenceHash(evalText)]);
  const evalNgrams = fiveGramSignatures(evalTokens);

  const candidates = [
    { text: 'the committee decided to break the ice before the final vote' }, // exact norm match
    { text: 'Yesterday they tried to break the ice before the final vote too.' }, // 5-gram overlap
    { text: 'A completely unrelated sentence about sailing across calm waters.' }, // clean
  ];
  const out = filterAgainstEval(candidates, evalHashes, evalNgrams);
  assert.equal(out.droppedExact, 1);
  assert.equal(out.droppedNgram, 1);
  assert.equal(out.kept.length, 1);
});

test('isCleanSentence and classifyCandidate enforce script and trigger buckets', () => {
  const ukGood = 'Вони нарешті звернули увагу на важливу проблему.';
  assert.equal(isCleanSentence('uk', ukGood, tokenizeSurface(ukGood), 'cyrillic'), true);
  assert.equal(
    isCleanSentence(
      'uk',
      'This is an English sentence here.',
      tokenizeSurface('This is an English sentence here.'),
      'cyrillic',
    ),
    false,
  );

  const enEnr = 'She decided to look after the garden.';
  assert.equal(classifyCandidate('en', enEnr, tokenizeSurface(enEnr)).bucket, 'enriched');
});
