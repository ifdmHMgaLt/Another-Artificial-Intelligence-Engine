import glob, os, sys
import pyarrow.parquet as pq

out_dir = "data"
os.makedirs(out_dir, exist_ok=True)
files = sorted(glob.glob("data/ruwiki-parquet/*.parquet"))
if not files:
    print("no parquet files", flush=True); sys.exit(1)
print("files:", files, flush=True)

train_path = os.path.join(out_dir, "ruwiki-train.txt")
val_path = os.path.join(out_dir, "ruwiki-val.txt")

docs = 0
train_bytes = 0
val_bytes = 0
first = True
with open(train_path, "w", encoding="utf-8") as ft, open(val_path, "w", encoding="utf-8") as fv:
    for fp in files:
        pf = pq.ParquetFile(fp)
        print("reading", fp, "rows:", pf.metadata.num_rows, "size:", os.path.getsize(fp), flush=True)
        for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
            texts = batch.column(0).to_pylist()
            for t in texts:
                if not t:
                    continue
                t = t.strip()
                if len(t) < 100:
                    continue
                rec = t + "\n\n"
                n = len(rec.encode("utf-8"))
                # last 1% of documents go to val (simple hash split on doc index)
                if docs % 100 == 99:
                    fv.write(rec); val_bytes += n
                else:
                    ft.write(rec); train_bytes += n
                docs += 1
        print(f"  cumulative docs={docs} train={train_bytes/1e6:.1f}MB val={val_bytes/1e6:.1f}MB", flush=True)
print(f"DONE docs={docs} train={train_bytes} val={val_bytes}", flush=True)
