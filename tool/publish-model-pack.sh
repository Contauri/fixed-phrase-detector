#!/usr/bin/env bash
set -euo pipefail

# Packages the staged fixed-phrase model files into a gzipped tarball, generates SHA256SUMS.txt,
# and uploads the tarball, optional parity_fixture.json, and checksums to a GitHub Release on
# Contauri/fixed-phrase-detector.
#
# Usage: bash tool/publish-model-pack.sh [version]
# Example: bash tool/publish-model-pack.sh v1

version="${1:-v1}"
if [[ ! "$version" =~ ^v[0-9]+$ ]]; then
  echo "Version must match v<number> (for example v1), got: $version" >&2
  exit 1
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ship_dir="${SHIP_DIR:-$repo_root/checkpoints/ship}"
repo="${GITHUB_REPO:-Contauri/fixed-phrase-detector}"
tag="${version}"
asset="contauri-mwe-model-${version}.tar.gz"
files=(mwe_student_int8.tflite mwe_bpe.bin thresholds.json)

for name in "${files[@]}"; do
  if [[ ! -f "$ship_dir/$name" ]]; then
    echo "Missing required model file: $ship_dir/$name" >&2
    exit 1
  fi
done

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
archive="$tmp_dir/$asset"
out_dir="$tmp_dir/out"
mkdir -p "$out_dir"

# Copy files into a flat temp dir so the archive has consistent permissions and no macOS metadata.
for name in "${files[@]}"; do
  cp "$ship_dir/$name" "$tmp_dir/$name"
  chmod 0644 "$tmp_dir/$name"
done
COPYFILE_DISABLE=1 tar -czf "$archive" -C "$tmp_dir" "${files[@]}"
mv "$archive" "$out_dir/$asset"

upload_files=("$out_dir/$asset")
sum_names=("$asset")
if [[ -f "$ship_dir/parity_fixture.json" ]]; then
  cp "$ship_dir/parity_fixture.json" "$out_dir/parity_fixture.json"
  chmod 0644 "$out_dir/parity_fixture.json"
  upload_files+=("$out_dir/parity_fixture.json")
  sum_names+=("parity_fixture.json")
fi

if command -v sha256sum >/dev/null 2>&1; then
  (cd "$out_dir" && sha256sum "${sum_names[@]}" > SHA256SUMS.txt)
else
  (cd "$out_dir" && shasum -a 256 "${sum_names[@]}" > SHA256SUMS.txt)
fi
upload_files+=("$out_dir/SHA256SUMS.txt")

sha256="$(awk -v f="$asset" '$2 == f {print $1}' "$out_dir/SHA256SUMS.txt")"
if [[ ! "$sha256" =~ ^[0-9a-f]{64}$ ]]; then
  echo "Unexpected SHA-256 digest: $sha256" >&2
  exit 1
fi

if gh release view "$tag" --repo "$repo" >/dev/null 2>&1; then
  gh release upload "$tag" "${upload_files[@]}" --repo "$repo" --clobber
else
  gh release create "$tag" "${upload_files[@]}" \
    --repo "$repo" \
    --title "${version}: 12-language INT8 LiteRT fixed-phrase model pack" \
    --notes "Pinned on-device fixed-phrase model pack (${asset}, SHA-256 ${sha256})."
fi

echo "Published ${repo} release ${tag} (${asset}, sha256=${sha256})"
