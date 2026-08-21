#!/usr/bin/env bash
#
# Download the DuckDB backend (disaster_ai_db.duckdb, ~4.7 GB) from Zenodo.
#
# The DuckDB binary is hosted separately from the code repository because of
# its size. It contains 36 H3-resolution-8 tables covering the case-study
# geography (~827,648 hexagonal cells per table) populated from FEMA NRI,
# HIFLD, US Census + ACS, and CDC/ATSDR SVI public-domain sources.
#
# Zenodo record:
#     https://zenodo.org/records/20388029
#     DOI: 10.5281/zenodo.20388029
#
# Usage:
#     bash scripts/download_data.sh [output_dir]
#
set -euo pipefail

OUTPUT_DIR="${1:-data}"
ZENODO_URL="${ZENODO_URL:-https://zenodo.org/records/20388029/files/disaster_ai_db.duckdb?download=1}"
EXPECTED_SHA256="${EXPECTED_SHA256:-58a9eb5acfed3bcd0b0e1e77048c205e415d1d7bf59630016ac72bfd86a52138}"

mkdir -p "${OUTPUT_DIR}"

echo "Downloading DuckDB from Zenodo (~4.7 GB) ..."
curl -L --fail --progress-bar -o "${OUTPUT_DIR}/disaster_ai_db.duckdb" "${ZENODO_URL}"

echo "Verifying SHA-256 ..."
COMPUTED=$(sha256sum "${OUTPUT_DIR}/disaster_ai_db.duckdb" | awk '{print $1}')
if [[ "${COMPUTED}" != "${EXPECTED_SHA256}" ]]; then
    echo "ERROR: SHA-256 mismatch." >&2
    echo "  expected: ${EXPECTED_SHA256}" >&2
    echo "  computed: ${COMPUTED}" >&2
    exit 1
fi

echo "Done. DuckDB available at ${OUTPUT_DIR}/disaster_ai_db.duckdb"
echo "Set DISASTER_DB_PATH=\${PWD}/${OUTPUT_DIR}/disaster_ai_db.duckdb in your .env"
