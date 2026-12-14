"""Train stock-level distribution heads with disjoint forecast periods."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import islice
import json
import math
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import StockDataset, CrossStockBatchSampler, collate_stocks
from .features import FEATURE_NAMES
from .model import MAX_TOKENS, ModelConfig, StockModel, losses
from .prepare import CACHE, load_manifest


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def make_loader(ds, args, training, device):
    sampler = CrossStockBatchSampler(ds, args.batch_size, seed=args.seed, shuffle=training)
    return DataLoader(ds, batch_sampler=sampler, collate_fn=collate_stocks,
                      num_workers=args.workers, persistent_workers=args.workers > 0,
                      pin_memory=device.type == "cuda")


def run_epoch(model, loader, device, args, optimizer=None):
    training = optimizer is not None
    model.train(training)
    limit = args.train_steps if training else args.val_steps
    steps = min(limit or len(loader), len(loader))
    seen = distinct = z_count = r_count = 0
    z_total = r_total = correct = 0.
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(islice(loader, steps), 1):
            z, returns = batch["z_targets"], batch["return_targets"]
            nz, nr = int(z.isfinite().sum()), int(returns.isfinite().sum())
            if training:
                optimizer.zero_grad(set_to_none=True)
            inputs = [batch[k].to(device, non_blocking=True) for k in ("x", "distances", "padding_mask")]
            out = model(*inputs)
            r_device = returns.to(device)
            metrics = losses(out, z.to(device), r_device, args.z_weight, args.return_weight)
            if not torch.isfinite(metrics["loss"]).item():
                raise FloatingPointError(f"Nonfinite loss on {batch['code']}, anchors {batch['anchor_date']}")
            if training:
                metrics["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip, error_if_nonfinite=True)
                optimizer.step()
            z_total += metrics["gmm_nll"].item() * nz
            r_total += metrics["tree_nll"].item() * nr
            correct += (((out["up_logits"] >= 0) == (r_device >= 0)) & r_device.isfinite()).sum().item()
            z_count += nz
            r_count += nr
            seen += len(returns)
            distinct += len(set(zip(batch["market"], batch["code"])))
            if step % args.log_every == 0:
                print(f"{'train' if training else 'validation'} {step}/{steps} "
                      f"GMM {z_total/max(z_count, 1):.5f}, tree {r_total/max(r_count, 1):.5f}, "
                      f"distinct/batch {distinct/step:.2f}", flush=True)
    if not r_count or (not z_count and args.z_weight):
        raise ValueError("No valid labels for an active task family. Check data or increase step limits.")
    gmm = z_total / max(1, z_count)
    tree = r_total / r_count
    return dict(loss=args.z_weight * gmm + args.return_weight * tree,
                gmm_nll=gmm, tree_nll=tree, direction_accuracy=correct / r_count,
                samples=seen, z_labels=z_count, return_labels=r_count,
                distinct_per_batch=distinct / steps)


def save_checkpoint(path, state):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        torch.save(state, tmp)
    Path(tmp.name).replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=Path("data/stock_network/run"))
    parser.add_argument("--train-start", help="Earliest first target date, YYYYMMDD")
    parser.add_argument("--train-end", default="20251231", help="Latest seventh training target date")
    parser.add_argument("--val-end", help="Latest seventh validation target date (default: last available)")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--expert-dim", type=int, default=64)
    parser.add_argument("--components", type=int, default=3)
    parser.add_argument("--tree-depth", type=int, default=100)
    parser.add_argument("--z-weight", type=float, default=1.)
    parser.add_argument("--return-weight", type=float, default=1.)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--clip", type=float, default=1.)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-steps", type=int, default=0, help="Cap batches per epoch, 0 for all")
    parser.add_argument("--val-steps", type=int, default=0, help="Cap validation batches, 0 for all")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--resume", type=Path, help="Continue from a last.pt with the same config and cache")
    parser.add_argument("--plan", action="store_true", help="Count samples without training or writing files")
    args = parser.parse_args(argv)
    if (min(args.batch_size, args.epochs, args.log_every) < 1
            or min(args.seed, args.workers, args.train_steps, args.val_steps) < 0
            or not 30 <= args.max_tokens <= MAX_TOKENS):
        parser.error("Check batch size, epochs, workers, step counts, seed and history length (30..1440)")
    if (not all(math.isfinite(v) for v in (args.lr, args.clip, args.z_weight, args.return_weight))
            or min(args.lr, args.clip) <= 0 or min(args.z_weight, args.return_weight) < 0
            or args.z_weight + args.return_weight <= 0):
        parser.error("Use positive lr and clip and nonnegative loss weights with a positive sum")
    try:
        manifest = args.cache / "manifest.json"
        digest = sha256(manifest.read_bytes()).hexdigest()
        records = load_manifest(args.cache)
        next_day = datetime.strptime(args.train_end, "%Y%m%d") + timedelta(days=1)
        train = StockDataset(records, args.train_start, args.train_end, args.max_tokens)
        val = StockDataset(records, next_day, args.val_end, args.max_tokens)
        if not len(train) or not len(val):
            raise ValueError("Empty split. Check --train-end and allow 30 history days and 7 targets.")
        if train.input_dim != val.input_dim or train.input_dim != len(FEATURE_NAMES):
            raise ValueError("Incompatible feature layout. Rebuild cache.")
        config = ModelConfig(input_dim=train.input_dim, d_model=args.d_model, nhead=args.heads,
                             num_layers=args.layers, dropout=args.dropout, num_experts=args.experts,
                             expert_dim=args.expert_dim, num_components=args.components,
                             tree_depth=args.tree_depth)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"{exc}. Check stock_network.prepare output.")
    print(f"Train through {args.train_end}: {len(train):,} samples / {len(train.counts)} tickers. "
          f"Validation from {next_day:%Y%m%d}: {len(val):,} samples / {len(val.counts)} tickers.")
    print(f"Input features {train.input_dim}, history <= {args.max_tokens}, batch size {args.batch_size}. "
          f"Missing turnover rows {sum(r['missing_turnover'] for r in records):,}, "
          f"HK pre_close links {sum(r['pre_close_links'] for r in records if r['market']=='HK'):,}.")
    if args.plan:
        return 0
    device = choose_device(args.device)
    print(f"Device {device}", flush=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    model = StockModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    training, validation = (make_loader(ds, args, is_train, device)
                            for ds, is_train in ((train, True), (val, False)))
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    best, start_epoch = math.inf, 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved["config"] != asdict(config) or saved["manifest_sha256"] != digest:
            parser.error("Resume requires identical model and training cache")
        for option in ("train_start", "train_end", "val_end", "max_tokens", "z_weight", "return_weight",
                       "val_steps", "train_steps", "seed", "batch_size", "lr"):
            if saved["options"][option] != options[option]:
                parser.error(f"Resume requires matching {option}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        best, start_epoch = saved["best_loss"], saved["epoch"]
        if start_epoch >= args.epochs:
            parser.error("--epochs is the total epoch count. Increase it to continue.")
    args.output.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, args.epochs):
        torch.manual_seed(args.seed + epoch)
        training.batch_sampler.set_epoch(epoch)
        print(f"Epoch {epoch+1}/{args.epochs}", flush=True)
        train_scores = run_epoch(model, training, device, args, optimizer)
        val_scores = run_epoch(model, validation, device, args)
        improved = val_scores["loss"] < best
        best = min(best, val_scores["loss"])
        scores = {"epoch": epoch + 1, "train": train_scores, "val": val_scores}
        print(json.dumps(scores), flush=True)
        state = dict(config=asdict(config), options=options, feature_names=FEATURE_NAMES,
                     manifest_sha256=digest, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     epoch=epoch + 1, best_loss=best, scores=scores)
        if improved:
            save_checkpoint(args.output / "best.pt", state)
        save_checkpoint(args.output / "last.pt", state)
        with (args.output / "metrics.jsonl").open("a" if epoch else "w", encoding="utf8") as f:
            print(json.dumps(scores), file=f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
