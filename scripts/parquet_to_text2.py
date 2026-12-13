import glob, os, sys
import pyarrow.parquet as pq

out_dir = "data"
os.makedirs(out_dir, exist_ok=True)
files = sorted(glob.glob("data/rutext-parquet/*.parquet"))
if not files:
    print("no parquet files", flush=True); sys.exit(1)
print("files:", len(files), flush=True)

train_path = os.path.join(out_dir, "rutext-train.txt")
val_path = os.path.join(out_dir, "rutext-val.txt")

docs = 0
train_bytes = 0
val_bytes = 0
by_src = {}
with open(train_path, "w", encoding="utf-8") as ft, open(val_path, "w", encoding="utf-8") as fv:
    for fp in files:
        pf = pq.ParquetFile(fp)
        print("reading", fp, "rows:", pf.metadata.num_rows, flush=True)
        for batch in pf.iter_batches(batch_size=2000, columns=["text", "src"]):
            texts = batch.column(0).to_pylist()
            srcs = batch.column(1).to_pylist()
            for t, srcc in zip(texts, srcs):
                if not t:
                    continue
                t = t.strip()
                if len(t) < 100:
                    continue
                rec = t + "\n\n"
                n = len(rec.encode("utf-8"))
                if docs % 100 == 99:
                    fv.write(rec); val_bytes += n
                else:
                    ft.write(rec); train_bytes += n
                by_src[srcc] = by_src.get(srcc, 0) + 1
                docs += 1
        print(f"  cumulative docs={docs} train={train_bytes/1e6:.0f}MB val={val_bytes/1e6:.0f}MB", flush=True)
print(f"DONE docs={docs} train={train_bytes} val={val_bytes}", flush=True)
print("by_src:", by_src, flush=True)
