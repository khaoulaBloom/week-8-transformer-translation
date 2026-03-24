# Transformer English-to-French Translation (PyTorch)

A practical AI project that implements a Transformer-based English-to-French translation system using PyTorch.

The project demonstrates the full NLP pipeline:
- text preprocessing and tokenization
- vocabulary building with special tokens
- token embeddings + positional encoding
- encoder-decoder Transformer architecture
- masking for correct training and autoregressive decoding
- training/validation loop with checkpoint export
- interactive terminal translation interface

## Project Structure

- `data.py` - dataset, tokenizer, vocabulary, train/valid split, padding collate function
- `model.py` - positional encoding, seq2seq Transformer model, mask creation helpers
- `train.py` - model training, validation, and checkpoint creation
- `translate.py` - checkpoint loading + interactive translation loop
- `main.py` - shortcut entrypoint to launch translator
- `checkpoint.pt` - trained model checkpoint (generated after training)

## Requirements

- Python `>=3.11`
- PyTorch

Install dependency:

```bash
python3 -m pip install torch
```

## How It Works

### 1) Data Pipeline
`data.py` provides:
- tokenization
- sentence pair dataset (`EN -> FR`)
- vocabulary with:
  - `<pad>`
  - `<bos>`
  - `<eos>`
  - `<unk>`
- batching with sequence padding

### 2) Model
`model.py` defines:
- token embeddings
- sinusoidal positional encoding
- `nn.Transformer` encoder-decoder stack
- source padding masks + target causal masks

### 3) Training
`train.py`:
- builds train/validation split
- trains with cross-entropy loss (ignoring `<pad>`)
- evaluates each epoch
- saves best checkpoint with:
  - model state
  - source/target vocabularies
  - config
  - phrase table fallback map

### 4) Inference
`translate.py`:
- loads checkpoint
- checks phrase-table fallback first for known phrases
- otherwise runs autoregressive greedy decoding token-by-token
- supports interactive terminal translation

## Training

```bash
python3 train.py --epochs 25 --batch-size 8 --output checkpoint.pt
```

Optional useful flags:
- `--lr 0.001`
- `--emb-size 128`
- `--nhead 4`
- `--layers 3`
- `--ffn 256`
- `--dropout 0.1`
- `--seed 42`

## Run Translator (Interactive)

```bash
python3 translate.py --checkpoint checkpoint.pt
```

Or use:

```bash
python3 main.py
```

Example session:

```text
EN> good morning
FR> bonjour

EN> i am happy
FR> je suis heureux
```

Type `exit` (or `quit`) to leave.

## Notes and Limitations

- The included dataset is intentionally small and local so the project works offline.
- Quality is strongest for sentences close to training patterns.
- For better generalization, replace the local corpus with a larger parallel dataset and retrain.

## Troubleshooting

### `ModuleNotFoundError: No module named 'torchtext'`
This project no longer requires `torchtext` for the offline dataset pipeline.

### Translation quality is weak
- Train for more epochs.
- Increase dataset size and diversity.
- Tune model size and batch settings.


