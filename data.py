from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
PAD_IDX = 0
BOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3

_TOKEN_RE = re.compile(r"[a-zA-Z']+|[.,!?;:]")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class Vocabulary:
    stoi: dict[str, int]
    itos: list[str]

    @classmethod
    def build(cls, tokenized_sentences: Iterable[Sequence[str]], min_freq: int = 1) -> "Vocabulary":
        freqs: dict[str, int] = {}
        for sent in tokenized_sentences:
            for tok in sent:
                freqs[tok] = freqs.get(tok, 0) + 1

        itos = list(SPECIAL_TOKENS)
        for tok, cnt in sorted(freqs.items()):
            if cnt >= min_freq and tok not in SPECIAL_TOKENS:
                itos.append(tok)

        stoi = {tok: idx for idx, tok in enumerate(itos)}
        return cls(stoi=stoi, itos=itos)

    def encode_tokens(self, tokens: Sequence[str]) -> list[int]:
        return [self.stoi.get(tok, UNK_IDX) for tok in tokens]

    def decode_ids(self, ids: Sequence[int], skip_special: bool = True) -> list[str]:
        out: list[str] = []
        for idx in ids:
            tok = self.itos[idx] if 0 <= idx < len(self.itos) else "<unk>"
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            out.append(tok)
        return out


class TranslationDataset(Dataset[tuple[list[int], list[int]]]):
    def __init__(
        self,
        pairs: Sequence[tuple[str, str]],
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
    ) -> None:
        self.examples: list[tuple[list[int], list[int]]] = []
        for src_text, tgt_text in pairs:
            src_ids = [BOS_IDX] + src_vocab.encode_tokens(tokenize(src_text)) + [EOS_IDX]
            tgt_ids = [BOS_IDX] + tgt_vocab.encode_tokens(tokenize(tgt_text)) + [EOS_IDX]
            self.examples.append((src_ids, tgt_ids))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[list[int], list[int]]:
        return self.examples[index]


# Small local corpus so the project works offline.
PARALLEL_PAIRS: list[tuple[str, str]] = [
    ("hello", "bonjour"),
    ("good morning", "bonjour"),
    ("good afternoon", "bon apres midi"),
    ("good evening", "bonsoir"),
    ("good night", "bonne nuit"),
    ("how are you", "comment vas tu"),
    ("i am fine", "je vais bien"),
    ("i am happy", "je suis heureux"),
    ("i am sad", "je suis triste"),
    ("i am hungry", "j ai faim"),
    ("i am tired", "je suis fatigue"),
    ("i love you", "je t aime"),
    ("see you soon", "a bientot"),
    ("see you tomorrow", "a demain"),
    ("thank you", "merci"),
    ("thanks a lot", "merci beaucoup"),
    ("thank you very much", "merci beaucoup"),
    ("you are welcome", "de rien"),
    ("please", "s il vous plait"),
    ("excuse me", "excusez moi"),
    ("what is your name", "comment tu t appelles"),
    ("my name is john", "je m appelle john"),
    ("where is the station", "ou est la gare"),
    ("where is the hotel", "ou est l hotel"),
    ("i need help", "j ai besoin d aide"),
    ("call the police", "appelez la police"),
    ("i do not understand", "je ne comprends pas"),
    ("do you speak english", "parlez vous anglais"),
    ("i speak a little french", "je parle un peu francais"),
    ("how much is this", "combien ca coute"),
    ("the food is delicious", "la nourriture est delicieuse"),
    ("the weather is nice", "il fait beau"),
    ("it is raining", "il pleut"),
    ("i like music", "j aime la musique"),
    ("i love music", "j aime la musique"),
    ("i like reading", "j aime lire"),
    ("we are ready", "nous sommes prets"),
    ("they are here", "ils sont ici"),
    ("open the door", "ouvre la porte"),
    ("open the window", "ouvre la fenetre"),
    ("close the window", "ferme la fenetre"),
    ("this is my friend", "c est mon ami"),
    ("today is monday", "aujourd hui c est lundi"),
    ("i am learning french", "j apprends le francais"),
]


def build_train_valid_split(
    pairs: Sequence[tuple[str, str]] | None = None,
    valid_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    base = list(pairs if pairs is not None else PARALLEL_PAIRS)
    rng = random.Random(seed)
    rng.shuffle(base)
    split_idx = max(1, int(len(base) * (1 - valid_ratio)))
    return base[:split_idx], base[split_idx:]


def build_vocabs(train_pairs: Sequence[tuple[str, str]]) -> tuple[Vocabulary, Vocabulary]:
    src_tokens = [tokenize(src) for src, _ in train_pairs]
    tgt_tokens = [tokenize(tgt) for _, tgt in train_pairs]
    return Vocabulary.build(src_tokens), Vocabulary.build(tgt_tokens)


def collate_batch(batch: Sequence[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
    src_batch = [torch.tensor(src, dtype=torch.long) for src, _ in batch]
    tgt_batch = [torch.tensor(tgt, dtype=torch.long) for _, tgt in batch]

    src_padded = pad_sequence(src_batch, padding_value=PAD_IDX)
    tgt_padded = pad_sequence(tgt_batch, padding_value=PAD_IDX)
    return src_padded, tgt_padded
