#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.032 GB for the Wikipedia and Reddit link-prediction CSVs.
# Estimated disk usage after extraction: 0.032 GB.

set -euo pipefail

cd /home/user

mkdir -p data/downloads/wikipedia data/downloads/reddit

# Official EAGLE Google Drive folder:
# https://drive.google.com/drive/folders/1pV3sKQyK-N5wvinwo6l7DuM26-hPBTPO
# Verified file: wikipedia/ml_wikipedia.csv, id 1mM1YoEz_dipRobi6G6RSzERnEMgc9LPl.
if [ ! -s data/downloads/wikipedia/ml_wikipedia.csv ]; then
  curl -L "https://drive.google.com/uc?id=1mM1YoEz_dipRobi6G6RSzERnEMgc9LPl" \
    -o data/downloads/wikipedia/ml_wikipedia.csv
fi

# Verified file: reddit/ml_reddit.csv, id 1-vruJRIkBGtirEsJBwDfCKVt2I85vFv-.
if [ ! -s data/downloads/reddit/ml_reddit.csv ]; then
  curl -L "https://drive.google.com/uc?id=1-vruJRIkBGtirEsJBwDfCKVt2I85vFv-" \
    -o data/downloads/reddit/ml_reddit.csv
fi
