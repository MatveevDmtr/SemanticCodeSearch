#!/usr/bin/env bash
# Run with: uv run --env-file .env bash scripts/ssh-tunnel.sh
set -euo pipefail

: "${CODEQA_SSH_HOST_ALIAS:?Set a personal SSH alias in the ignored .env}"
: "${CODEQA_SSH_LOCAL_PORT:=18082}"
: "${CODEQA_SSH_TARGET_HOST:=127.0.0.1}"
: "${CODEQA_SSH_TARGET_PORT:=8000}"

exec ssh -N -T \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -L "127.0.0.1:${CODEQA_SSH_LOCAL_PORT}:${CODEQA_SSH_TARGET_HOST}:${CODEQA_SSH_TARGET_PORT}" \
  "${CODEQA_SSH_HOST_ALIAS}"
