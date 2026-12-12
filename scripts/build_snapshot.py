#!/usr/bin/env python3
"""Build a FineWeb-Edu snapshot: train/val/test Parquet files from Hugging Face.

Ported from ``fineweb-snapshot.ipynb``. Builds a ~300M-token snapshot of
FineWeb-Edu (``sample-10BT`` config) as three Parquet files, split by
hashing the document id so no document leaks across splits. Pinning a
snapshot like this makes training reproducible — nobody re-downloads from
Hugging Face mid-training.

Requires the ``[data]`` extra: ``pip install -e .[data]`` (internet ON;
only the row groups actually consumed are downloaded).

    python scripts/build_snapshot.py --out fineweb_edu_snapshot
    python scripts/build_snapshot.py --smoke          # 2M-token mini snapshot

License: FineWeb-Edu is released under ODC-By 1.0 (+ Common Crawl Terms
of Use). Cite: Lozhkov et al. (2024), FineWeb-Edu.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

SHARD_TEMPLATE = "datasets/HuggingFaceFW/fineweb-edu/sample/10BT/{:03d}_00000.parquet"
COLUMNS = ["text", "id", "url", "token_count", "int_score"]


def split_of(doc_id):
    h = int(hashlib.md5(doc_id.encode("utf-8")).hexdigest()[:8], 16) % 1000
    return "train" if h < 950 else ("val" if h < 975 else "test")


def build_snapshot(out_dir, target_tokens=300_000_000, min_int_score=3,
                   min_tokens=128, max_tokens=16_384, max_shards=4):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    out_dir = Path(out_dir)
    print(f"target tokens={target_tokens:,}  min_int_score={min_int_score}  out={out_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):   # clean slate so a re-run never mixes snapshots
        old.unlink()

    writers = {s: pq.ParquetWriter(out_dir / f"{s}.parquet", schema=pa.schema([
        ("text", pa.string()), ("id", pa.string()), ("url", pa.string()),
        ("token_count", pa.int64()), ("int_score", pa.int64())]), compression="zstd", compression_level=3)
        for s in ["train", "val", "test"]}
    stats = {s: {"docs": 0, "gpt2_tokens": 0} for s in writers}
    seen_ids, scanned = set(), 0
    total_kept_tokens, t0 = 0, time.time()
    shards_used = []

    try:
        fs = HfFileSystem()
        for shard_idx in range(max_shards):
            if total_kept_tokens >= target_tokens:
                break
            shard_path = SHARD_TEMPLATE.format(shard_idx)
            shards_used.append(shard_path)
            print(f"reading {shard_path} ...")
            with fs.open(shard_path, "rb") as f:
                pf = pq.ParquetFile(f)
                for batch in pf.iter_batches(batch_size=8192, columns=COLUMNS):
                    d = batch.to_pydict()
                    scanned += len(d["id"])
                    per_split = {"train": [], "val": [], "test": []}
                    for i in range(len(d["id"])):
                        n_tok = d["token_count"][i]
                        if d["int_score"][i] < min_int_score or not (min_tokens <= n_tok <= max_tokens):
                            continue
                        doc_id = d["id"][i]
                        if doc_id in seen_ids:
                            continue
                        seen_ids.add(doc_id)
                        per_split[split_of(doc_id)].append(i)
                        stats[split_of(doc_id)]["docs"] += 1
                        stats[split_of(doc_id)]["gpt2_tokens"] += int(n_tok)
                        total_kept_tokens += int(n_tok)
                    for s, idxs in per_split.items():
                        if idxs:
                            table = pa.table({c: pa.array([d[c][i] for i in idxs]) for c in COLUMNS})
                            writers[s].write_table(table)
                    if scanned % (8192 * 10) < 8192:
                        print(f"  scanned={scanned:,} kept_tokens={total_kept_tokens:,} "
                              f"({total_kept_tokens / max(1, target_tokens):.0%}) elapsed={time.time() - t0:.0f}s")
                    if total_kept_tokens >= target_tokens:
                        break
    finally:
        for w in writers.values():
            w.close()

    manifest = {
        "source_dataset": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "shards_read": shards_used,
        "license": "ODC-By 1.0 (Open Data Collections Attribution) + Common Crawl Terms of Use",
        "paper": "Lozhkov et al. 2024, FineWeb-Edu (arXiv:2406.17557)",
        "filter": {"min_int_score": min_int_score, "min_gpt2_tokens": min_tokens, "max_gpt2_tokens": max_tokens},
        "target_gpt2_tokens": target_tokens,
        "scanned_docs": scanned,
        "splits": stats,
        "total_gpt2_tokens": total_kept_tokens,
        "split_method": "md5(id) mod 1000: <950 train, <975 val, else test",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))

    # verify: no document id may appear in two splits
    split_ids = {}
    for s in ["train", "val", "test"]:
        p = out_dir / f"{s}.parquet"
        t = pq.read_table(p, columns=["id", "token_count", "text"])
        split_ids[s] = set(t.column("id").to_pylist())
        sample = t.column("text")[0].as_py()[:100] if t.num_rows else ""
        print(f"{s}: docs={t.num_rows:,} gpt2_tokens={sum(t.column('token_count').to_pylist()):,} "
              f"size={p.stat().st_size / 1e6:.0f} MB  sample={sample!r}")
    overlap = (split_ids["train"] & split_ids["val"]) | (split_ids["train"] & split_ids["test"]) \
        | (split_ids["val"] & split_ids["test"])
    print("id overlap across splits:", len(overlap), "(expect 0)")
    print(f"done in {time.time() - t0:.0f}s -> {out_dir}")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build a FineWeb-Edu Parquet snapshot")
    ap.add_argument("--out", default="fineweb_edu_snapshot")
    ap.add_argument("--target-tokens", type=int, default=300_000_000)
    ap.add_argument("--min-int-score", type=int, default=3)
    ap.add_argument("--max-shards", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="2M-token mini snapshot, 1 shard (pipeline test)")
    args = ap.parse_args(argv)

    target = 2_000_000 if args.smoke else args.target_tokens
    max_shards = 1 if args.smoke else args.max_shards
    build_snapshot(args.out, target_tokens=target, min_int_score=args.min_int_score,
                   max_shards=max_shards)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
