from hashlib import sha256
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

root = Path(__file__).resolve().parents[3] / "fineweb-edu"
source = root / "sample-520BT"
output = root / "sample-520BT-dedup"


def hash_file(path):
    hashes = []
    for batch in pq.ParquetFile(path, memory_map=True).iter_batches(batch_size=4096, columns=["text"]):
        hashes.extend(sha256(text.encode()).digest() for text in batch.column("text").to_pylist())
    return hashes


def write_file(path, keep):
    parquet = pq.ParquetFile(path, memory_map=True)
    with pq.ParquetWriter(output / path.name, parquet.schema_arrow) as writer:
        start = 0
        for batch in parquet.iter_batches(batch_size=4096, use_threads=False):
            end = start + len(batch)
            selected = batch.filter(keep[start:end])
            if len(selected):
                writer.write_batch(selected)
            start = end


if __name__ == "__main__":
    files = sorted(source.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(source)
    output.mkdir()

    seen = set()
    masks = []
    with Pool(32) as pool:
        for hashes in pool.imap(hash_file, files):
            keep = np.zeros(len(hashes), dtype=bool)
            for i, h in enumerate(hashes):
                if h not in seen:
                    seen.add(h)
                    keep[i] = True
            masks.append(keep)

        print(f"去重前: {sum(map(len, masks)):,}，去重后: {len(seen):,}", flush=True)
        del seen
        pool.starmap(write_file, zip(files, masks))
