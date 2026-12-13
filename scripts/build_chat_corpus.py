#!/usr/bin/env python3
"""Rebuild the Russian chat corpus (9-11 GB target) outside /tmp.

Sources (all reachable without VPN):
  1. Fascinat0r/taiga_corpus_subtitles ru split (HF): Taiga TV-series subtitles,
     text column + series_title/episode grouping (document = one episode).
  2. wecover/OPUS_OpenSubtitles (HF mirror of OPUS-OpenSubtitles): every pair
     folder whose name contains 'ru' as one side; the Russian side column is
     taken as dialogue lines, chunked into documents of 50 lines.

One subtitle line = one line of text. Documents are separated by a blank line.
Filter per line: has Cyrillic, letters >= 35% of non-space chars, len <= 500.
Exact-duplicate lines are dropped globally (dedup across pair folders and
across Taiga/OPUS sources) so the 9-11 GB target is unique text, not repeats.

Downloads land in data/chatdata/src/, clean corpus in
data/chatdata/corpus/chat_ru_10gb_clean.txt. Raw parquet files are deleted
after extraction unless --keep-src is passed.
"""
import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.request

CYR = re.compile(r"[а-яА-ЯёЁ]")
LETTER = re.compile(r"[A-Za-zА-Яа-яЁё]")


def fetch(url, dest, tries=4):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, dest)
            return dest
        except Exception as e:
            print(f"fetch retry {attempt+1} {url}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed {url}")


def clean_line(s):
    if s is None:
        return None
    s = s.strip().lstrip("\ufeff")
    if not s or len(s) > 500:
        return None
    if "-->" in s:
        return None
    if not CYR.search(s):
        return None
    letters = len(LETTER.findall(s))
    nonspace = len(re.sub(r"\s", "", s))
    if nonspace == 0 or letters / nonspace < 0.35:
        return None
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-gb", type=float, default=10.0)
    ap.add_argument("--root", default="data/chatdata")
    ap.add_argument("--keep-src", action="store_true")
    args = ap.parse_args()
    target = int(args.target_gb * 1e9)

    import pyarrow.parquet as pq

    src_dir = os.path.join(args.root, "src")
    corpus_dir = os.path.join(args.root, "corpus")
    os.makedirs(src_dir, exist_ok=True)
    os.makedirs(corpus_dir, exist_ok=True)
    out_path = os.path.join(corpus_dir, "chat_ru_10gb_clean.txt")

    seen = set()
    written = 0
    lines_total = 0

    def emit(line):
        nonlocal written, lines_total
        h = hashlib.md5(line.encode("utf-8")).digest()
        if h in seen:
            return False
        seen.add(h)
        lines_total += 1
        return True

    tmp_out = out_path + ".part"
    with open(tmp_out, "w", encoding="utf-8", newline="\n") as out:
        def write_doc(lines):
            nonlocal written
            kept = [l for l in lines if l is not None and emit(l)]
            if not kept:
                return
            block = "\n".join(kept) + "\n\n"
            out.write(block)
            written += len(block.encode("utf-8"))

        # ---- 1. Taiga ru (documents = episodes) ----
        for shard in ("ru-00000-of-00002.parquet", "ru-00001-of-00002.parquet"):
            url = f"https://huggingface.co/datasets/Fascinat0r/taiga_corpus_subtitles/resolve/main/data/{shard}"
            path = fetch(url, os.path.join(src_dir, shard))
            table = pq.read_table(path, columns=["text", "series_title", "episode", "line_number"])
            texts = table.column("text").to_pylist()
            titles = table.column("series_title").to_pylist()
            eps = table.column("episode").to_pylist()
            cur_key, buf = None, []
            for t, st, ep in zip(texts, titles, eps):
                key = (st, ep)
                if key != cur_key:
                    if buf:
                        write_doc(buf)
                    cur_key, buf = key, []
                buf.append(clean_line(t))
            if buf:
                write_doc(buf)
            print(f"taiga {shard}: bytes={written} lines={lines_total}", flush=True)
            if not args.keep_src:
                os.remove(path)

        # ---- 2. OPUS mirror: all pair folders containing ru ----
        api = "https://huggingface.co/api/datasets/wecover/OPUS_OpenSubtitles/tree/main/OpenSubtitles?recursive=false"
        req = urllib.request.Request(api, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            pairs = [d["path"].split("/")[-1] for d in json.loads(r.read()) if d["type"] == "directory"]
        ru_pairs = sorted({p for p in pairs if "ru" in p.split("-")})
        print(f"opus ru pairs: {ru_pairs}", flush=True)

        for pair in ru_pairs:
            if written >= target:
                break
            other = pair.split("-ru")[0] if pair.startswith("ru-") else "ru"
            # folder is <langA>-<langB>; ru side column name is the ru side
            sides = pair.split("-")
            ru_side = sides.index("ru")
            fname = f"opus_{pair}_train.parquet"
            url = f"https://huggingface.co/datasets/wecover/OPUS_OpenSubtitles/resolve/main/OpenSubtitles/{pair}/train.parquet"
            try:
                path = fetch(url, os.path.join(src_dir, fname))
            except Exception as e:
                print(f"skip {pair}: {e}", flush=True)
                continue
            table = pq.read_table(path)
            cols = table.column_names
            # columns are language codes; pick the ru column positionally if unnamed
            col = None
            for c in cols:
                if c.lower().startswith("ru"):
                    col = c
                    break
            if col is None:
                col = cols[ru_side] if ru_side < len(cols) else cols[0]
            texts = table.column(col).to_pylist()
            buf = []
            for t in texts:
                buf.append(clean_line(t))
                if len(buf) >= 50:
                    write_doc(buf)
                    buf = []
                    if written >= target:
                        break
            if buf:
                write_doc(buf)
            print(f"opus {pair} col={col}: bytes={written} lines={lines_total}", flush=True)
            if not args.keep_src:
                os.remove(path)

    os.replace(tmp_out, out_path)
    size = os.path.getsize(out_path)
    print(f"DONE corpus={out_path} bytes={size} lines={lines_total} target={target}")
    print(f"range_ok={9e9 <= size <= 11e9}")


if __name__ == "__main__":
    main()
