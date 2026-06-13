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
# Estimated disk usage after extraction: 0.594 GB.

set -euo pipefail

cd /home/user

mkdir -p data/downloads/wikipedia data/downloads/reddit data/downloads/lastfm data/downloads/askubuntu data/downloads/superuser data/downloads/Contacts data/downloads/wikitalk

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

# Verified file: lastfm/ml_lastfm.csv, id 1OGGyFJbrIcTibz3727-1Ik8F2wCK-I1z.
if [ ! -s data/downloads/lastfm/ml_lastfm.csv ]; then
  curl -L "https://drive.google.com/uc?id=1OGGyFJbrIcTibz3727-1Ik8F2wCK-I1z" \
    -o data/downloads/lastfm/ml_lastfm.csv
fi

# Verified file: askubuntu/ml_askubuntu.csv, id 1OSsvKXnbCJm8XptVCYhNifvJ9k_MOusR.
if [ ! -s data/downloads/askubuntu/ml_askubuntu.csv ]; then
  curl -L "https://drive.google.com/uc?id=1OSsvKXnbCJm8XptVCYhNifvJ9k_MOusR" \
    -o data/downloads/askubuntu/ml_askubuntu.csv
fi

# Verified file: superuser/ml_superuser.csv, id 11W6qWPlgxIRwcGVv3a0jIEF3x0NhfJgj.
if [ ! -s data/downloads/superuser/ml_superuser.csv ]; then
  curl -L "https://drive.google.com/uc?id=11W6qWPlgxIRwcGVv3a0jIEF3x0NhfJgj" \
    -o data/downloads/superuser/ml_superuser.csv
fi

# Verified file: Contacts/ml_Contacts.csv, id 1A7ovcQSekz44IDjV6qjIOH2gjvgYIozY.
if [ ! -s data/downloads/Contacts/ml_Contacts.csv ]; then
  curl -L "https://drive.google.com/uc?id=1A7ovcQSekz44IDjV6qjIOH2gjvgYIozY" \
    -o data/downloads/Contacts/ml_Contacts.csv
fi

# Verified file: wikitalk/ml_wikitalk.csv, id 1Hew5QiV1o5-bguT-8eWVi3e7LCfFDlUM.
# This file is large enough to require Google Drive's confirmation endpoint.
if [ ! -s data/downloads/wikitalk/ml_wikitalk.csv ]; then
  curl -L "https://drive.usercontent.google.com/download?id=1Hew5QiV1o5-bguT-8eWVi3e7LCfFDlUM&export=download&confirm=t" \
    -o data/downloads/wikitalk/ml_wikitalk.csv
fi
