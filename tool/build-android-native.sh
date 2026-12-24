#!/usr/bin/env bash
set -euo pipefail

# Cross-compile libmwe_core.so with JNI bindings for Android (arm64-v8a, armeabi-v7a, x86_64)
# with 16 KB ELF segment alignment (#295 CMP-2), then verify PT_LOAD alignment and JNI exports.
# Usage: bash tool/build-android-native.sh <out-dir>

OUT_DIR="${1:-}"
if [[ -z "$OUT_DIR" ]]; then
  echo "Usage: $0 <out-dir>" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO_ROOT/native/mwe-core/Cargo.toml"
SDK_ROOT="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
NDK_DIR="${ANDROID_NDK_HOME:-${ANDROID_NDK_LATEST_HOME:-$SDK_ROOT/ndk/27.2.12479018}}"

if [[ ! -d "$NDK_DIR" ]]; then
  echo "Android NDK not found at $NDK_DIR (set ANDROID_NDK_HOME)" >&2
  exit 1
fi

case "$(uname -s)" in
  Darwin) HOST_TAG="darwin-x86_64" ;;
  Linux) HOST_TAG="linux-x86_64" ;;
  *) echo "Unsupported host OS: $(uname -s)" >&2; exit 1 ;;
esac

TOOLCHAIN="$NDK_DIR/toolchains/llvm/prebuilt/$HOST_TAG/bin"
export PATH="$HOME/.cargo/bin:$TOOLCHAIN:$PATH"

EXPECTED_JNI_SYMBOLS=(
  Java_app_contauri_mwe_NativeMweCore_clauseSliceJson
  Java_app_contauri_mwe_NativeMweCore_emb4DequantizeFallback
  Java_app_contauri_mwe_NativeMweCore_emb4EmbedSequence
  Java_app_contauri_mwe_NativeMweCore_emb4Free
  Java_app_contauri_mwe_NativeMweCore_emb4HiddenSize
  Java_app_contauri_mwe_NativeMweCore_emb4Open
  Java_app_contauri_mwe_NativeMweCore_emb4OpenFile
  Java_app_contauri_mwe_NativeMweCore_mbpeEncodeWordsJson
  Java_app_contauri_mwe_NativeMweCore_mbpeFree
  Java_app_contauri_mwe_NativeMweCore_mbpeOpen
  Java_app_contauri_mwe_NativeMweCore_mbpeOpenFile
  Java_app_contauri_mwe_NativeMweCore_normWord
  Java_app_contauri_mwe_NativeMweCore_stage1Free
  Java_app_contauri_mwe_NativeMweCore_stage1MatchJson
  Java_app_contauri_mwe_NativeMweCore_stage1Open
  Java_app_contauri_mwe_NativeMweCore_stage1OpenFile
  Java_app_contauri_mwe_NativeMweCore_tokenizeSurfaceJson
)

build_abi() {
  local target="$1"
  local abi="$2"
  local linker="$3"
  local env_key
  env_key="CARGO_TARGET_$(echo "$target" | tr '[:lower:]-' '[:upper:]_')_LINKER"
  echo "Building $abi ($target)..."
  env "$env_key=$TOOLCHAIN/$linker" \
    CARGO_TARGET_DIR="$REPO_ROOT/native/mwe-core/target" \
    RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384" \
    cargo build --release --manifest-path "$MANIFEST" --target "$target" --features jni
  mkdir -p "$OUT_DIR/$abi"
  cp "$REPO_ROOT/native/mwe-core/target/$target/release/libmwe_core.so" "$OUT_DIR/$abi/libmwe_core.so"
}

verify_abi() {
  local abi="$1"
  local so="$OUT_DIR/$abi/libmwe_core.so"
  local readobj="$TOOLCHAIN/llvm-readobj"
  local nm_bin="$TOOLCHAIN/llvm-nm"
  if [[ ! -x "$readobj" || ! -x "$nm_bin" ]]; then
    echo "Missing llvm-readobj or llvm-nm in $TOOLCHAIN" >&2
    exit 1
  fi

  local alignments load_count=0 bad=0
  alignments="$("$readobj" --program-headers "$so" | awk '/Type: PT_LOAD/{flag=1; next} flag && /Alignment:/{print $2; flag=0}')"
  while IFS= read -r align; do
    [[ -z "$align" ]] && continue
    load_count=$((load_count + 1))
    if [[ "$align" != "16384" ]]; then
      echo "ERROR: $abi PT_LOAD alignment is $align (expected 16384)" >&2
      bad=1
    fi
  done <<< "$alignments"
  if [[ "$load_count" -eq 0 ]]; then
    echo "ERROR: $abi has no PT_LOAD segments" >&2
    exit 1
  fi
  if [[ "$bad" -ne 0 ]]; then
    exit 1
  fi

  local exported
  exported="$("$nm_bin" -D --defined-only "$so" | awk '/Java_app_contauri_mwe_NativeMweCore_/ {print $3}')"
  local missing=0
  for sym in "${EXPECTED_JNI_SYMBOLS[@]}"; do
    if ! grep -qx "$sym" <<< "$exported"; then
      echo "ERROR: $abi missing JNI export $sym" >&2
      missing=1
    fi
  done
  if [[ "$missing" -ne 0 ]]; then
    exit 1
  fi
  echo "Verified $abi: $load_count PT_LOAD segments at 16384, ${#EXPECTED_JNI_SYMBOLS[@]} JNI exports OK"
}

build_abi "aarch64-linux-android" "arm64-v8a" "aarch64-linux-android33-clang"
build_abi "armv7-linux-androideabi" "armeabi-v7a" "armv7a-linux-androideabi33-clang"
build_abi "x86_64-linux-android" "x86_64" "x86_64-linux-android33-clang"

ls -lh "$OUT_DIR"/*/libmwe_core.so
for abi in arm64-v8a armeabi-v7a x86_64; do
  verify_abi "$abi"
done
