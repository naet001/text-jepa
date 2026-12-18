#!/usr/bin/env python3
"""Build an external-memory index from a FineWeb snapshot (train split only)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from text_jepa.checkpoint import find_checkpoint, load_model  # noqa: E402
from text_jepa.data import find_snapshot_dir  # noqa: E402
from text_jepa.memory import build_memory_from_snapshot  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build external memory index")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--data-dir", required=True, help="FineWeb snapshot dir")
    ap.add_argument("--out", default="models/memory_ft.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--split", default="train", help="train only (leakage guard)")
    args = ap.parse_args(argv)
    if args.split != "train":
        raise SystemExit("refusing to index a non-train split (leakage guard)")
    snap = find_snapshot_dir(args.data_dir)
    if snap is None:
        raise SystemExit(f"no FineWeb snapshot under {args.data_dir}")
    model, tok, cfg, _ = load_model(find_checkpoint(args.checkpoint), device=args.device)
    mem = build_memory_from_snapshot(model.context_encoder, tok, snap, cfg.seq_len,
                                     device=args.device, split=args.split)
    mem.save(args.out)
    print(f"indexed {len(mem)} chunks -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
