#!/usr/bin/env bash
set -euo pipefail

# Cross-compile libmwe_core.so with JNI bindings for Android (arm64-v8a, armeabi-v7a, x86_64)
# with 16 KB ELF segment alignment (#295 CMP-2).
# Usage: bash tool/build-android-native.sh <out-dir>

OUT_DIR="${1:-}"
if [[ -z "$OUT_DIR" ]]; then
  echo "Usage: $0 <out-dir>" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO_ROOT/native/mwe-core/Cargo.toml"
NDK_DIR="${ANDROID_NDK_HOME:-${ANDROID_HOME:-$HOME/Library/Android/sdk}/ndk/27.2.12479018}"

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

build_abi "aarch64-linux-android" "arm64-v8a" "aarch64-linux-android33-clang"
build_abi "armv7-linux-androideabi" "armeabi-v7a" "armv7a-linux-androideabi33-clang"
build_abi "x86_64-linux-android" "x86_64" "x86_64-linux-android33-clang"

ls -lh "$OUT_DIR"/*/libmwe_core.so
READOBJ="$TOOLCHAIN/llvm-readobj"
if [[ -x "$READOBJ" ]]; then
  for abi in arm64-v8a armeabi-v7a x86_64; do
    echo "=== PT_LOAD alignment: $abi ==="
    "$READOBJ" --program-headers "$OUT_DIR/$abi/libmwe_core.so" | awk '/Type: PT_LOAD/{flag=1} flag{print} flag && /Alignment:/{flag=0}' | grep -E 'Type:|Alignment:'
  done
fi
