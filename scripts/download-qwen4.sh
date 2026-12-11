#!/usr/bin/env bash
# Downloads the Qwen4-35B-A3B test files into /f/ai-models/qwen4-35b-a3b and checks each against its published SHA-256.
# Interrupted downloads resume. The UD-Q3_K_XL main file already carries the updated MTP head (Hugging Face commit of 2026-12-07).
set -u
DIR=/f/ai-models/qwen4-35b-a3b
BASE=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main
mkdir -p "$DIR"

get() { # repo path, size in bytes, sha256
  local out="$DIR/$(basename "$1")" try
  for try in $(seq 1 40); do
    [ -f "$out" ] && [ "$(stat -c %s "$out")" -eq "$2" ] && break
    curl -sSL --fail -C - -o "$out" "$BASE/$1" || { echo "$(date -u +%FT%TZ) retry $try for $1"; sleep 20; }
  done
  if [ "$(sha256sum "$out" | cut -d' ' -f1)" = "$3" ]; then
    echo "$(date -u +%FT%TZ) OK $out"
  else
    echo "$(date -u +%FT%TZ) SHA256 MISMATCH $out"; return 1
  fi
}

get UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf 19360743520 8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810 &
get UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf 11520258240 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 &
get MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf 431124544 641fb7844ce537112ac48b6a73d24dc5069eddb206e8a4f9e2fe21511640546c &
wait
echo "$(date -u +%FT%TZ) download finished"
