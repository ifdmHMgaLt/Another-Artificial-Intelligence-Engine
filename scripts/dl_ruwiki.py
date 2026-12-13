import os, ssl, sys, urllib.request

ctx = ssl._create_unverified_context()
outdir = "data/ruwiki-parquet"
os.makedirs(outdir, exist_ok=True)
print("proxy env:", {k: v for k, v in os.environ.items() if "PROXY" in k.upper()}, flush=True)
for i in range(5):
    fname = f"train-{i:05d}-of-00021.parquet"
    path = os.path.join(outdir, fname)
    if os.path.exists(path) and os.path.getsize(path) > 1000000:
        print("have", fname, os.path.getsize(path), flush=True)
        continue
    url = f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.ru/{fname}"
    print("downloading", fname, flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "aaie/1"})
    tmp = path + ".tmp"
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
    with opener.open(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)
    print("done", fname, os.path.getsize(path), flush=True)
print("ALL_DONE", flush=True)
