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
# Estimated total download size: 0.594 GB for the Wikipedia, Reddit, LastFM, AskUbuntu, SuperUser, Contacts, and WikiTalk link-prediction CSVs.
# Estimated disk usage after extraction: about 0.5 GB (the hidden-test datasets
# SuperUser, Contacts and WikiTalk keep only their pre-test rows; their test
# period is held by the hidden evaluator, see data/splits.json).

set -euo pipefail

cd /home/user

mkdir -p data/downloads/wikipedia data/downloads/reddit data/downloads/lastfm data/downloads/askubuntu data/downloads/superuser data/downloads/Contacts data/downloads/wikitalk

download_csv() {
  local path="$1"
  local min_bytes="$2"
  local url="$3"
  local bytes=0

  if [ -s "${path}" ]; then
    bytes=$(wc -c < "${path}")
    if [ "${bytes}" -ge "${min_bytes}" ]; then
      return
    fi
    echo "Existing ${path} is unexpectedly small (${bytes} bytes); refetching." >&2
    rm -f "${path}"
  fi

  curl --fail --location --retry 3 --retry-delay 2 "${url}" -o "${path}"

  bytes=$(wc -c < "${path}")
  if [ "${bytes}" -lt "${min_bytes}" ]; then
    echo "Downloaded ${path} is unexpectedly small (${bytes} bytes); expected at least ${min_bytes} bytes." >&2
    exit 1
  fi
}

# Hidden-test datasets: fetch the public file to a temporary path and keep only
# the train + validation rows (data/visible_split.py, standard library only).
download_pretest() {
  local ds="$1"
  local url="$2"
  local dir="data/downloads/${ds}"
  local path="${dir}/ml_${ds}.csv"
  local marker="${dir}/.pretest_only"
  local want
  want=$(python3 data/visible_split.py rows "${ds}")
  if [ -s "${path}" ] && [ -f "${marker}" ] && [ "$(($(wc -l < "${path}") - 1))" -eq "${want}" ]; then
    return
  fi
  local tmp="${dir}/.full_download.csv"
  curl --fail --location --retry 3 --retry-delay 2 "${url}" -o "${tmp}"
  python3 data/visible_split.py cut "${ds}" "${tmp}" "${path}"
  rm -f "${tmp}"
  touch "${marker}"
}

# Official EAGLE Google Drive folder:
# https://drive.google.com/drive/folders/1pV3sKQyK-N5wvinwo6l7DuM26-hPBTPO
# Verified file: wikipedia/ml_wikipedia.csv, id 1mM1YoEz_dipRobi6G6RSzERnEMgc9LPl.
download_csv data/downloads/wikipedia/ml_wikipedia.csv 5000000 \
  "https://drive.google.com/uc?id=1mM1YoEz_dipRobi6G6RSzERnEMgc9LPl"

# Verified file: reddit/ml_reddit.csv, id 1-vruJRIkBGtirEsJBwDfCKVt2I85vFv-.
download_csv data/downloads/reddit/ml_reddit.csv 25000000 \
  "https://drive.google.com/uc?id=1-vruJRIkBGtirEsJBwDfCKVt2I85vFv-"

# Verified file: lastfm/ml_lastfm.csv, id 1OGGyFJbrIcTibz3727-1Ik8F2wCK-I1z.
download_csv data/downloads/lastfm/ml_lastfm.csv 45000000 \
  "https://drive.google.com/uc?id=1OGGyFJbrIcTibz3727-1Ik8F2wCK-I1z"

# Verified file: askubuntu/ml_askubuntu.csv, id 1OSsvKXnbCJm8XptVCYhNifvJ9k_MOusR.
download_csv data/downloads/askubuntu/ml_askubuntu.csv 35000000 \
  "https://drive.google.com/uc?id=1OSsvKXnbCJm8XptVCYhNifvJ9k_MOusR"

# Verified file: superuser/ml_superuser.csv, id 11W6qWPlgxIRwcGVv3a0jIEF3x0NhfJgj.
download_pretest superuser \
  "https://drive.google.com/uc?id=11W6qWPlgxIRwcGVv3a0jIEF3x0NhfJgj"

# Verified file: Contacts/ml_Contacts.csv, id 1A7ovcQSekz44IDjV6qjIOH2gjvgYIozY.
download_pretest Contacts \
  "https://drive.google.com/uc?id=1A7ovcQSekz44IDjV6qjIOH2gjvgYIozY"

# Verified file: wikitalk/ml_wikitalk.csv, id 1Hew5QiV1o5-bguT-8eWVi3e7LCfFDlUM.
# This file is large enough to require Google Drive's confirmation endpoint.
download_pretest wikitalk \
  "https://drive.usercontent.google.com/download?id=1Hew5QiV1o5-bguT-8eWVi3e7LCfFDlUM&export=download&confirm=t"
