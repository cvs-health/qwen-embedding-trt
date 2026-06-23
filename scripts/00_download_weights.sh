#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 CVS Health Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Download model weights from GCS to a local directory.
# Runs on the host (outside Docker) so Workbench ADC auth is used directly.
#
# Usage:
#   bash scripts/00_download_weights.sh gs://bucket/path/to/checkpoint [./weights]

set -euo pipefail

GCS_URI="${1:?usage: $0 <gs://uri> [dest]}"
DEST="${2:-./weights}"

echo "Downloading ${GCS_URI} → ${DEST}"
gcloud storage cp -r "${GCS_URI}" "${DEST}"
echo "Done. Weights at ${DEST}"
