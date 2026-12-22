#!/usr/bin/env bash
set -euo pipefail

# Verify and publish a UnifiedMweV4 release pack to Contauri/fixed-phrase-detector.
# Usage: bash tool/publish-model-pack.sh <tag> <pack-dir>

TAG="${1:-}"
PACK_DIR="${2:-}"
REPO="${GITHUB_REPOSITORY:-Contauri/fixed-phrase-detector}"

if [[ ! "$TAG" =~ ^v[0-9]+(\.[0-9]+)*$ ]]; then
  echo "Usage: $0 <v-tag> <pack-dir>" >&2
  exit 1
fi
if [[ -z "$PACK_DIR" || ! -d "$PACK_DIR" ]]; then
  echo "Missing pack directory: $PACK_DIR" >&2
  exit 1
fi

ASSET="contauri-mwe-model-${TAG}.tar.gz"
FIXTURE="$PACK_DIR/parity_fixture.json"
METRICS="$PACK_DIR/metrics.json"
SUMS="$PACK_DIR/SHA256SUMS.txt"

for req in "$PACK_DIR/$ASSET" "$FIXTURE" "$METRICS" "$SUMS"; do
  test -s "$req"
done

(cd "$PACK_DIR" && sha256sum -c SHA256SUMS.txt)
SHA="$(awk -v f="$ASSET" '$2 == f {print $1}' "$SUMS")"
NOTES="12-language UnifiedMweV4 split LiteRT (emb4_b32_bb8) + MWE1 v1 binary Stage 1 lexicon (${ASSET}, SHA-256 ${SHA})."

if gh release view "$TAG" --repo "$REPO" >/dev/null 2>&1; then
  gh release upload "$TAG" "$PACK_DIR/$ASSET" "$FIXTURE" "$METRICS" "$SUMS" --repo "$REPO" --clobber
else
  gh release create "$TAG" "$PACK_DIR/$ASSET" "$FIXTURE" "$METRICS" "$SUMS" \
    --repo "$REPO" \
    --title "${TAG}: 12-language UnifiedMweV4 LiteRT + MWE1 binary lexicon pack" \
    --notes "$NOTES"
fi
