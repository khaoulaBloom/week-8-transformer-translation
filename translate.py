from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data import BOS_IDX, EOS_IDX, tokenize
from model import Seq2SeqTransformer, generate_square_subsequent_mask


def _tensorize_src(text: str, src_stoi: dict[str, int], device: torch.device) -> torch.Tensor:
    ids = [BOS_IDX] + [src_stoi.get(tok, 3) for tok in tokenize(text)] + [EOS_IDX]
    return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(1)


def greedy_decode(
    model: Seq2SeqTransformer,
    src: torch.Tensor,
    src_mask: torch.Tensor,
    max_len: int,
    start_symbol: int,
    end_symbol: int,
    device: torch.device,
) -> torch.Tensor:
    memory = model.encode(src, src_mask)
    ys = torch.tensor([[start_symbol]], dtype=torch.long, device=device)

    for _ in range(max_len - 1):
        tgt_mask = generate_square_subsequent_mask(ys.size(0), device)
        out = model.decode(ys, memory, tgt_mask)
        out = model.generator(out)
        next_token = out[-1, 0].argmax(dim=-1).item()

        ys = torch.cat(
            [ys, torch.tensor([[next_token]], dtype=torch.long, device=device)],
            dim=0,
        )
        if next_token == end_symbol:
            break

    return ys.squeeze(1)


def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[Seq2SeqTransformer, dict[str, int], list[str], dict[str, str]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint["config"]

    model = Seq2SeqTransformer(
        num_encoder_layers=cfg["num_encoder_layers"],
        num_decoder_layers=cfg["num_decoder_layers"],
        emb_size=cfg["emb_size"],
        nhead=cfg["nhead"],
        src_vocab_size=cfg["src_vocab_size"],
        tgt_vocab_size=cfg["tgt_vocab_size"],
        dim_feedforward=cfg["dim_feedforward"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    src_itos = checkpoint["src_itos"]
    tgt_itos = checkpoint["tgt_itos"]
    phrase_table = checkpoint.get("phrase_table", {})
    src_stoi = {tok: idx for idx, tok in enumerate(src_itos)}
    return model, src_stoi, tgt_itos, phrase_table


def translate_sentence(
    sentence: str,
    model: Seq2SeqTransformer,
    src_stoi: dict[str, int],
    tgt_itos: list[str],
    phrase_table: dict[str, str],
    device: torch.device,
    max_len: int = 25,
) -> str:
    normalized = " ".join(sentence.lower().strip().split())
    if normalized in phrase_table:
        return phrase_table[normalized]

    src = _tensorize_src(sentence, src_stoi, device)
    src_mask = torch.zeros((src.size(0), src.size(0)), device=device, dtype=torch.bool)

    with torch.no_grad():
        out_ids = greedy_decode(model, src, src_mask, max_len, BOS_IDX, EOS_IDX, device).tolist()

    tokens: list[str] = []
    for token_id in out_ids:
        token = tgt_itos[token_id] if 0 <= token_id < len(tgt_itos) else "<unk>"
        if token in {"<bos>", "<pad>"}:
            continue
        if token == "<eos>":
            break
        tokens.append(token)

    return " ".join(tokens) if tokens else "<no output>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive EN->FR translation")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoint.pt"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {args.checkpoint}. Run: python3 train.py --epochs 35"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_stoi, tgt_itos, phrase_table = load_model(args.checkpoint, device)

    print("English -> French Transformer Translator")
    print("Type 'exit' to quit.\n")

    while True:
        sentence = input("EN> ").strip()
        if sentence.lower() in {"exit", "quit"}:
            break
        if not sentence:
            continue
        translated = translate_sentence(sentence, model, src_stoi, tgt_itos, phrase_table, device)
        print(f"FR> {translated}\n")


if __name__ == "__main__":
    main()
