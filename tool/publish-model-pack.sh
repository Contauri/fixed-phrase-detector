#!/usr/bin/env bash
set -euo pipefail

# Verify and publish a modular UnifiedMweV4 release (mwe_base + 12 language packs) to Contauri/fixed-phrase-detector.
# Usage: bash tool/publish-model-pack.sh <tag> <pack-dir>

TAG="${1:-}"
PACK_DIR="${2:-}"
REPO="${GITHUB_REPOSITORY:-Contauri/fixed-phrase-detector}"
LANGS=(en es ca fr de it pt nl pl sv ru uk)

if [[ ! "$TAG" =~ ^v[0-9]+(\.[0-9]+)*$ ]]; then
  echo "Usage: $0 <v-tag> <pack-dir>" >&2
  exit 1
fi
if [[ -z "$PACK_DIR" || ! -d "$PACK_DIR" ]]; then
  echo "Missing pack directory: $PACK_DIR" >&2
  exit 1
fi

BASE_ASSET="contauri-mwe-base-${TAG}.tar.gz"
FIXTURE="$PACK_DIR/parity_fixture.json"
METRICS="$PACK_DIR/metrics.json"
SUMS="$PACK_DIR/SHA256SUMS.txt"

FILES=("$PACK_DIR/$BASE_ASSET" "$FIXTURE" "$METRICS" "$SUMS")
for lang in "${LANGS[@]}"; do
  FILES+=("$PACK_DIR/contauri-mwe-lang-${lang}-${TAG}.tar.gz")
done
for req in "${FILES[@]}"; do
  test -s "$req"
done

(cd "$PACK_DIR" && sha256sum -c SHA256SUMS.txt)
BASE_SHA="$(awk -v f="$BASE_ASSET" '$2 == f {print $1}' "$SUMS")"
NOTES="Modular 12-language UnifiedMweV4 release (${BASE_ASSET}, SHA-256 ${BASE_SHA}) with per-language EMB4 v1 embeddings, single-language MWE1 v1 Stage 1 slices, and thresholds."

if gh release view "$TAG" --repo "$REPO" >/dev/null 2>&1; then
  gh release upload "$TAG" "${FILES[@]}" --repo "$REPO" --clobber
else
  gh release create "$TAG" "${FILES[@]}" \
    --repo "$REPO" \
    --title "${TAG}: modular 12-language UnifiedMweV4 packs" \
    --notes "$NOTES"
fi
