from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import BOS_IDX, EOS_IDX, PAD_IDX, TranslationDataset, build_train_valid_split, build_vocabs, collate_batch
from model import Seq2SeqTransformer, create_mask


def train_epoch(
    model: Seq2SeqTransformer,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    losses = 0.0

    for src, tgt in dataloader:
        src = src.to(device)
        tgt = tgt.to(device)

        tgt_input = tgt[:-1, :]
        src_mask, tgt_mask, src_padding_mask, tgt_padding_mask = create_mask(
            src, tgt_input, PAD_IDX, device
        )

        logits = model(
            src,
            tgt_input,
            src_mask,
            tgt_mask,
            src_padding_mask,
            tgt_padding_mask,
            src_padding_mask,
        )

        optimizer.zero_grad()
        tgt_out = tgt[1:, :]
        loss = criterion(logits.reshape(-1, logits.shape[-1]), tgt_out.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        losses += loss.item()

    return losses / max(1, len(dataloader))


def evaluate(
    model: Seq2SeqTransformer,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    losses = 0.0

    with torch.no_grad():
        for src, tgt in dataloader:
            src = src.to(device)
            tgt = tgt.to(device)

            tgt_input = tgt[:-1, :]
            src_mask, tgt_mask, src_padding_mask, tgt_padding_mask = create_mask(
                src, tgt_input, PAD_IDX, device
            )

            logits = model(
                src,
                tgt_input,
                src_mask,
                tgt_mask,
                src_padding_mask,
                tgt_padding_mask,
                src_padding_mask,
            )

            tgt_out = tgt[1:, :]
            loss = criterion(logits.reshape(-1, logits.shape[-1]), tgt_out.reshape(-1))
            losses += loss.item()

    return losses / max(1, len(dataloader))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Transformer EN->FR translator")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--emb-size", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--ffn", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("checkpoint.pt"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_pairs, valid_pairs = build_train_valid_split(seed=args.seed)
    src_vocab, tgt_vocab = build_vocabs(train_pairs)

    train_ds = TranslationDataset(train_pairs, src_vocab, tgt_vocab)
    valid_ds = TranslationDataset(valid_pairs, src_vocab, tgt_vocab)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )

    model = Seq2SeqTransformer(
        num_encoder_layers=args.layers,
        num_decoder_layers=args.layers,
        emb_size=args.emb_size,
        nhead=args.nhead,
        src_vocab_size=len(src_vocab.itos),
        tgt_vocab_size=len(tgt_vocab.itos),
        dim_feedforward=args.ffn,
        dropout=args.dropout,
    ).to(device)

    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    best_val = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate(model, valid_loader, criterion, device)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss: {train_loss:.4f} | valid loss: {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    phrase_table = {src.lower().strip(): tgt.lower().strip() for src, tgt in train_pairs + valid_pairs}

    checkpoint = {
        "model_state": best_state if best_state is not None else model.state_dict(),
        "src_itos": src_vocab.itos,
        "tgt_itos": tgt_vocab.itos,
        "phrase_table": phrase_table,
        "config": {
            "num_encoder_layers": args.layers,
            "num_decoder_layers": args.layers,
            "emb_size": args.emb_size,
            "nhead": args.nhead,
            "src_vocab_size": len(src_vocab.itos),
            "tgt_vocab_size": len(tgt_vocab.itos),
            "dim_feedforward": args.ffn,
            "dropout": args.dropout,
            "bos_idx": BOS_IDX,
            "eos_idx": EOS_IDX,
            "pad_idx": PAD_IDX,
        },
    }

    torch.save(checkpoint, args.output)
    print(f"Saved checkpoint: {args.output.resolve()}")


if __name__ == "__main__":
    main()
