#!/usr/bin/env python3
"""Train the P2 decoder on frozen JEPA latents (teacher-forced CE)."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from text_jepa.checkpoint import find_checkpoint, load_model  # noqa: E402
from text_jepa.data import load_parquet_snapshot, find_snapshot_dir  # noqa: E402
from text_jepa.decoder import CausalLatentDecoder, decoder_loss, encode_with  # noqa: E402

_PRESETS = ()


def train_decoder(model, tok, cfg, train_data, device, steps=500, out=None):
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    dec = CausalLatentDecoder(cfg, len(tok.vocab), pad_id=tok.pad_id).to(device)
    opt = torch.optim.AdamW(dec.parameters(), lr=3e-4, weight_decay=0.01)
    g = torch.Generator().manual_seed(cfg.seed)
    dec.train()
    last = None
    for step in range(int(steps)):
        idx = torch.randint(0, len(train_data), (min(cfg.batch_size, len(train_data)),),
                            generator=g)
        seqs = torch.as_tensor(train_data[idx]).to(device)
        with torch.no_grad():
            lat = encode_with(model, seqs, device).detach()
        loss = decoder_loss(dec, lat, seqs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
        opt.step()
        last = float(loss.detach())
        if step % 25 == 0 or step == steps - 1:
            print(f"decoder step {step}/{steps} ce={last:.4f}")
    if out:
        dec.save(out, cfg)
    return dec, last


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train latent decoder (frozen encoder)")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="models/decoder.pt")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    snap = find_snapshot_dir(args.data_dir)
    if snap is None:
        raise SystemExit(f"no FineWeb snapshot under {args.data_dir}")
    model, tok, cfg, _ = load_model(find_checkpoint(args.checkpoint), device=str(device))
    _, train_data, _val, _test = load_parquet_snapshot(cfg, snap, tok.tokenizer_type,
                                                       Path(args.out).parent)
    t0 = time.time()
    train_decoder(model, tok, cfg, train_data, device, steps=args.steps, out=args.out)
    print(f"saved decoder -> {args.out} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
