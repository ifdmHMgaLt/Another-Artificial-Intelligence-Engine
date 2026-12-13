import json, ssl, urllib.request
ctx = ssl._create_unverified_context()
url = "https://huggingface.co/api/datasets/wikimedia/wikipedia?full=false"
req = urllib.request.Request(url, headers={"User-Agent": "aaie/1"})
d = json.loads(urllib.request.urlopen(req, context=ctx, timeout=60).read())
for s in d.get("siblings", []):
    if "/20231101.ru/" in s["rfilename"] or s["rfilename"].startswith("20231101.ru/"):
        print(s["rfilename"])
