#!/bin/bash
# Smoke test: one short generation per placement mode.
# Usage: ./test.sh path/to/model.gguf
set -e
MODEL="${1:?usage: ./test.sh model.gguf}"
BIN=./build/bin/llama-chat

echo "== 1/3 · auto placement (--moe-gpu auto) =="
printf "Say hello in one short sentence.\n\n" | "$BIN" -m "$MODEL" --moe-gpu auto --no-transcript -n 24

echo "== 2/3 · experts in RAM (--cpu-moe) =="
printf "Say hello in one short sentence.\n\n" | "$BIN" -m "$MODEL" --cpu-moe --no-transcript -n 24

echo "== 3/3 · SSD tier (--ssd-tier) =="
printf "Say hello in one short sentence.\n\n" | "$BIN" -m "$MODEL" --ssd-tier --no-transcript -n 24

echo "OK — expected after each reply: a coherent sentence + [prefill/gen tok/s] stats"
