import os, ssl, time, urllib.request

ctx = ssl._create_unverified_context()
outdir = "data/ruwiki-parquet"
os.makedirs(outdir, exist_ok=True)

def download(i):
    fname = f"train-{i:05d}-of-00021.parquet"
    path = os.path.join(outdir, fname)
    if os.path.exists(path) and os.path.getsize(path) > 1000000:
        return f"have {fname} {os.path.getsize(path)}"
    tmp = path + ".tmp"
    have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    url = f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.ru/{fname}"
    for attempt in range(12):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "aaie/1"})
            if have:
                req.add_header("Range", f"bytes={have}-")
            opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
            with opener.open(req, timeout=180) as r:
                mode = "ab" if have and r.status == 206 else "wb"
                with open(tmp, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
            os.replace(tmp, path)
            return f"done {fname} {os.path.getsize(path)}"
        except Exception as e:
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            print(f"retry {fname} attempt {attempt} have={have} err={e}", flush=True)
            time.sleep(5)
    return f"FAIL {fname}"

for i in range(5):
    print(download(i), flush=True)
print("ALL_DONE", flush=True)
