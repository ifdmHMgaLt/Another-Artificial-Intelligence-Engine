#!/usr/bin/env python3
"""Rebuild the clean Russian chat corpus outside /tmp.

Inputs (data/chatdata/src/):
  opus_ru_v2024.txt.gz, opus_ru_v2018.txt.gz, opus_ru_v2016.txt.gz
      OPUS mono ru, one subtitle line per line.
  taiga.zip (optional)
      Taiga "All subtitles" archive; only *.ru.txt members are used,
      tab-separated fields, document = one series file.

Filter per line (same as the lost session-44 corpus): non-empty, length <= 500,
has Cyrillic, letters >= 35% of non-space chars, no SRT markers ("-->", or a
leading timecode). Documents are separated by a blank line. OPUS documents are
chunks of 50 kept lines; Taiga document = whole series/episode file.
No cross-version dedup (matches the session-44 recipe). Target 9-11 GB;
stream stops once the target is reached so the file does not overshoot.
"""
import argparse
import gzip
import os
import re
import sys
import zipfile

CYR = re.compile(r"[а-яА-ЯёЁ]")
LETTER = re.compile(r"[A-Za-zА-Яа-яЁё]")
TC = re.compile(r"^\d{1,2}:\d{2}:\d{2}")
ARR = re.compile(r"-->")

TARGET = 10_000_000_000  # stop emitting after this many bytes written


def clean(raw: str):
    s = raw.strip().lstrip("\ufeff")
    if not s or len(s) > 500:
        return None
    if ARR.search(s) or TC.match(s):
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
    ap.add_argument("--src", default="data/chatdata/src")
    ap.add_argument("--out", default="data/chatdata/corpus/chat_ru_10gb_clean.txt")
    ap.add_argument("--target", type=int, default=TARGET)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    written = 0
    lines_total = 0

    with open(args.out, "w", encoding="utf-8", newline="\n") as out:
        def write_doc(kept):
            nonlocal written, lines_total
            if not kept:
                return
            block = "\n".join(kept) + "\n\n"
            out.write(block)
            written += len(block.encode("utf-8"))
            lines_total += len(kept)

        # OPUS versions, newest first
        for ver in ("2024", "2018", "2016"):
            path = os.path.join(args.src, f"opus_ru_v{ver}.txt.gz")
            if not os.path.exists(path):
                print(f"skip missing {path}", flush=True)
                continue
            buf = []
            with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
                for raw in f:
                    c = clean(raw.rstrip("\n"))
                    if c is not None:
                        buf.append(c)
                    if len(buf) >= 50:
                        write_doc(buf)
                        buf = []
                        if written >= args.target:
                            break
                else:
                    if buf:
                        write_doc(buf)
                        buf = []
            print(f"opus v{ver}: bytes={written} lines={lines_total}", flush=True)
            if written >= args.target:
                break

        # Taiga (only if present): document = one .ru.txt member
        tpath = os.path.join(args.src, "taiga.zip")
        if written < args.target and os.path.exists(tpath):
            with zipfile.ZipFile(tpath) as z:
                for name in z.namelist():
                    if not name.endswith(".ru.txt"):
                        continue
                    kept = []
                    with z.open(name) as fh:
                        for raw in fh:
                            # Taiga lines: tab-separated fields; text is the last field
                            line = raw.decode("utf-8", errors="ignore").rstrip("\n")
                            parts = line.split("\t")
                            text = parts[-1] if len(parts) > 1 else line
                            c = clean(text)
                            if c is not None:
                                kept.append(c)
                    write_doc(kept)
                    if written >= args.target:
                        break
            print(f"taiga: bytes={written} lines={lines_total}", flush=True)

    size = os.path.getsize(args.out)
    print(f"DONE out={args.out} bytes={size} lines={lines_total}")
    print(f"range_ok={9_000_000_000 <= size <= 11_000_000_000}")


if __name__ == "__main__":
    main()
