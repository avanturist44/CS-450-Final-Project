#!/usr/bin/env bash
set -euo pipefail

mkdir -p data/nstdb
cd data

if [ ! -f ptb-xl/ptbxl_database.csv ]; then
  curl -L -o ptb-xl.zip https://physionet.org/content/ptb-xl/get-zip/1.0.3/
  unzip -q ptb-xl.zip -d ptb-xl-tmp
  if [ -f ptb-xl-tmp/ptbxl_database.csv ]; then
    mv ptb-xl-tmp ptb-xl
  else
    mv ptb-xl-tmp/*/ ptb-xl
    rmdir ptb-xl-tmp
  fi
  rm ptb-xl.zip
fi

for name in bw ma em; do
  for ext in dat hea; do
    curl -L -s -o "nstdb/$name.$ext" "https://physionet.org/files/nstdb/1.0.0/$name.$ext"
  done
done

echo "data is in $(pwd)"
