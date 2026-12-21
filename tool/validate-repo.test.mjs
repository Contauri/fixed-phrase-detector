import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { APP_LANGUAGES } from '../src/languages.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const sigmoid = (x) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, x))));

test('config/thresholds.json covers all 12 AppLanguages with consistent probabilities', () => {
  const data = JSON.parse(readFileSync(join(root, 'config/thresholds.json'), 'utf8'));
  assert.ok(data.app_lang_map && data.per_lang, 'missing app_lang_map or per_lang');
  for (const lang of APP_LANGUAGES) {
    const key = data.app_lang_map[lang];
    assert.ok(key, `missing app_lang_map entry for ${lang}`);
    assert.ok(data.per_lang[key], `missing per_lang entry ${key} for ${lang}`);
  }
  for (const [key, entry] of Object.entries(data.per_lang)) {
    for (const mode of ['hp', 'f1']) {
      const probs = entry[mode];
      const logits = entry[`${mode}_logits`];
      assert.equal(probs?.length, 2, `${key}.${mode} must have 2 probabilities`);
      assert.equal(logits?.length, 2, `${key}.${mode}_logits must have 2 logits`);
      for (let i = 0; i < 2; i++) {
        assert.ok(Number.isFinite(logits[i]), `${key}.${mode}_logits[${i}] must be finite`);
        const expected = sigmoid(logits[i]);
        assert.ok(
          Math.abs(probs[i] - expected) < 1e-5,
          `${key}.${mode}[${i}] (${probs[i]}) != sigmoid(${logits[i]}) (${expected})`,
        );
      }
    }
  }
});

test('GitHub workflows pin actions, drop checkout credentials, and isolate write permissions', () => {
  const dir = join(root, '.github/workflows');
  const files = readdirSync(dir)
    .filter((f) => /\.ya?ml$/.test(f))
    .sort();
  assert.ok(files.length > 0, 'expected workflow files');

  for (const file of files) {
    const text = readFileSync(join(dir, file), 'utf8');
    assert.match(text, /^permissions:\s*\{\s*\}\s*$/m, `${file}: top-level permissions must be {}`);
    assert.doesNotMatch(text, /\bsecrets\b/, `${file}: workflows must not reference secrets`);

    for (const match of text.matchAll(/uses:\s*([^\s#]+)/g)) {
      const ref = match[1];
      assert.match(ref, /@[0-9a-f]{40}$/, `${file}: unpinned action ${ref}`);
    }

    const lines = text.split('\n');
    for (let i = 0; i < lines.length; i++) {
      if (/uses:\s*actions\/checkout@/.test(lines[i])) {
        const block = lines.slice(i, i + 8).join('\n');
        assert.match(block, /persist-credentials:\s*false/, `${file}: checkout must set persist-credentials: false`);
      }
    }

    if (file === 'release-pack.yml') {
      const [beforePublish, publishPart] = text.split(/\n  publish:\n/);
      assert.ok(publishPart, 'release-pack.yml must define a publish job');
      assert.doesNotMatch(beforePublish, /contents:\s*write/, 'only publish job may write contents');
      assert.match(publishPart, /needs:\s*verify/, 'publish job must need verify');
      assert.match(publishPart, /contents:\s*write/, 'publish job must declare contents: write');
    } else {
      assert.doesNotMatch(text, /:\s*write\b/, `${file}: must stay read-only`);
    }
  }
});
