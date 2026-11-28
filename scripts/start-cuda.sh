#!/bin/sh
set -eu
devices=$(/app/llama-server --list-devices 2>&1)
if ! printf '%s\n' "$devices" | grep -Eq 'CUDA[0-9]+:'; then
  printf '%s\n' 'No compatible CUDA device detected.' >&2
  exit 1
fi
draft=/models/mtp-Qwen3.5-4B-Q4_0.gguf
case "${RAG_LLM_MTP:-true}" in
  1|[Tt]|[Tt][Rr][Uu][Ee]|[Yy]|[Yy][Ee][Ss]|[Oo][Nn])
    if [ -f "$draft" ]; then
      set -- "$@" --spec-type draft-mtp --model-draft "$draft" --spec-draft-ngl all
    fi
    ;;
esac
exec /app/llama-server "$@"
