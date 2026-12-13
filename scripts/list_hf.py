import json, ssl, urllib.request

ctx = ssl._create_unverified_context()
for repo in ["PotatoHD/ru-text-corpus", "wikimedia/wikipedia", "PleIAs/Russian-PD"]:
    url = f"https://huggingface.co/api/datasets/{repo}?full=false"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "aaie/1"})
        with urllib.request.urlopen(req, context=ctx, timeout=60) as r:
            d = json.loads(r.read().decode())
        sibs = d.get("siblings", [])
        print("==", repo, "files:", len(sibs))
        total = 0
        for s in sibs[:20]:
            print(" ", s["rfilename"], s.get("size"))
        # used size from card data may be elsewhere
        print(" usedStorage:", d.get("usedStorage"))
    except Exception as e:
        print("==", repo, "ERROR", e)
