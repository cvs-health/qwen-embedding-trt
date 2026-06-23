#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Build a TRT engine from ONNX via trtexec.
#
# Run inside nvcr.io/nvidia/tritonserver:25.12-py3 (ships trtexec at
# /usr/src/tensorrt/bin/trtexec). Must be the SAME container as serving —
# TRT engine plans are not portable across TRT versions.
#
# Usage:
#   bash scripts/02_build_engine.sh ./model.onnx ./model.plan
#
# Optional env overrides:
#   MIN_BATCH=1 OPT_BATCH=32 MAX_BATCH=64 SEQ_LEN=384 PRECISION=bf16

set -euo pipefail

ONNX="${1:?usage: $0 <onnx> <plan>}"
PLAN="${2:?usage: $0 <onnx> <plan>}"

MIN_BATCH="${MIN_BATCH:-1}"
OPT_BATCH="${OPT_BATCH:-32}"
MAX_BATCH="${MAX_BATCH:-64}"
SEQ_LEN="${SEQ_LEN:-384}"
PRECISION="${PRECISION:-bf16}"

TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
if [[ ! -x "${TRTEXEC}" ]]; then
  TRTEXEC="$(command -v trtexec || true)"
fi
if [[ -z "${TRTEXEC}" || ! -x "${TRTEXEC}" ]]; then
  echo "FAIL: trtexec not found. Run inside the NGC tritonserver:25.12-py3 container, or set TRTEXEC=/path/to/trtexec." >&2
  exit 1
fi

case "${PRECISION}" in
  bf16) PRECISION_FLAG="--bf16" ;;
  fp16) PRECISION_FLAG="--fp16" ;;
  fp32) PRECISION_FLAG="" ;;
  *)    echo "FAIL: unsupported PRECISION=${PRECISION}" >&2; exit 1 ;;
esac

echo "Building engine with TRT version: $("${TRTEXEC}" --version 2>&1 | head -n1)"
echo "  ONNX:      ${ONNX}"
echo "  Plan:      ${PLAN}"
echo "  Batches:   min=${MIN_BATCH} opt=${OPT_BATCH} max=${MAX_BATCH}"
echo "  Seq len:   ${SEQ_LEN}"
echo "  Precision: ${PRECISION}"
echo

"${TRTEXEC}" \
  --onnx="${ONNX}" \
  --saveEngine="${PLAN}" \
  --minShapes="input_ids:${MIN_BATCH}x${SEQ_LEN},attention_mask:${MIN_BATCH}x${SEQ_LEN}" \
  --optShapes="input_ids:${OPT_BATCH}x${SEQ_LEN},attention_mask:${OPT_BATCH}x${SEQ_LEN}" \
  --maxShapes="input_ids:${MAX_BATCH}x${SEQ_LEN},attention_mask:${MAX_BATCH}x${SEQ_LEN}" \
  ${PRECISION_FLAG}

echo
echo "Done. Engine: ${PLAN} ($(du -h "${PLAN}" | cut -f1))"
