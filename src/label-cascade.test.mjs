import test from 'node:test';
import assert from 'node:assert/strict';
import { mergeTeacherVotes, shouldRunTieBreaker } from './label-cascade.mjs';

const phraseA = { tokens: [2, 5], text: 'belde op', type: 'separable', isDiscontinuous: true };
const phraseB = { tokens: [1, 2], text: 'Na afloop', type: 'set', isDiscontinuous: false };

test('shouldRunTieBreaker handles full3, cascade-pos, and cascade-strict', () => {
  assert.equal(shouldRunTieBreaker('full3', [], []), true);
  assert.equal(shouldRunTieBreaker('full3', [phraseA], [phraseA]), true);

  // cascade-pos skips DeepSeek only when both agree empty.
  assert.equal(shouldRunTieBreaker('cascade-pos', [], []), false);
  assert.equal(shouldRunTieBreaker('cascade-pos', [phraseA], [phraseA]), true);
  assert.equal(shouldRunTieBreaker('cascade-pos', [phraseA], []), true);
  assert.equal(shouldRunTieBreaker('cascade-pos', [], [phraseB]), true);

  // cascade-strict skips DeepSeek whenever token-ID sets match.
  assert.equal(shouldRunTieBreaker('cascade-strict', [], []), false);
  assert.equal(shouldRunTieBreaker('cascade-strict', [phraseA], [{ ...phraseA, type: 'idiom' }]), false);
  assert.equal(shouldRunTieBreaker('cascade-strict', [phraseA], [phraseB]), true);
  assert.equal(shouldRunTieBreaker('cascade-strict', [phraseA], []), true);
});

test('mergeTeacherVotes separates 3/3, 2/3, and 1/3 spans and breaks type ties deterministically', () => {
  const merged = mergeTeacherVotes({
    'qwen4-35b-a3b': {
      phrases: [
        { ...phraseA, type: 'idiom' },
        phraseB,
        { tokens: [8, 9], text: 'qwen only', type: 'set', isDiscontinuous: false },
      ],
    },
    'mistral-5-nano': {
      phrases: [{ ...phraseA, type: 'separable' }, phraseB],
    },
    'deepseek-v4.1-flash': {
      phrases: [
        { ...phraseA, type: 'separable' },
        { tokens: [4, 5], text: 'ds only', type: 'lvc', isDiscontinuous: false },
      ],
    },
  });

  assert.equal(merged.phrases.length, 2);
  assert.equal(merged.singleVotes.length, 2);

  // phraseB has 2 votes (qwen + mistral) and appears first by token index 1.
  assert.deepEqual(merged.phrases[0].tokens, [1, 2]);
  assert.equal(merged.phrases[0].votes, 2);
  assert.equal(merged.phrases[0].type, 'set');

  // phraseA has 3 votes and majority type 'separable'.
  assert.deepEqual(merged.phrases[1].tokens, [2, 5]);
  assert.equal(merged.phrases[1].votes, 3);
  assert.equal(merged.phrases[1].type, 'separable');

  // 1-vote spans are kept separately so training can ignore them in loss.
  assert.deepEqual(
    merged.singleVotes.map((p) => p.text),
    ['ds only', 'qwen only'],
  );

  // Type tie breaks toward mistral-5-nano over deepseek-v4.1-flash and qwen4-35b-a3b.
  const tied = mergeTeacherVotes({
    'qwen4-35b-a3b': { phrases: [{ ...phraseA, type: 'idiom' }] },
    'mistral-5-nano': { phrases: [{ ...phraseA, type: 'separable' }] },
  });
  assert.equal(tied.phrases[0].type, 'separable');
});
