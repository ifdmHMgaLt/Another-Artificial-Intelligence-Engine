#!/usr/bin/env bash
set -u
mkdir -p data/ruwiki-parquet
cd data/ruwiki-parquet
for i in 0 1 2 3 4; do
  f=$(printf "train-%05d-of-00021.parquet" $i)
  url="https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.ru/$f"
  if [ -s "$f" ]; then echo "have $f $(stat -c%s "$f")"; continue; fi
  echo "downloading $f"
  curl -L --ssl-no-revoke --retry 3 -o "$f.tmp" "$url" && mv "$f.tmp" "$f"
  echo "done $f $(stat -c%s "$f")"
done
ls -lh
