from pathlib import Path

import sentencepiece as spm
import soundfile as sf
import torch
from torch.utils.data import Dataset

PAD_ID = BLANK_ID = 0
BOS_ID = 1
EOS_ID = 2
SAMPLE_RATE = 16000
TRAIN_SPLITS = ("train-clean-100", "train-clean-360", "train-other-500")


def transcripts(root, splits):
    root = Path(root)
    for split in splits:
        manifests = sorted((root / split).glob("*/*/*.trans.txt"))
        if not manifests:
            raise FileNotFoundError(f"No LibriSpeech transcripts in {root / split}")
        for manifest in manifests:
            with manifest.open(encoding="utf-8") as source:
                for line in source:
                    utterance, text = line.strip().split(maxsplit=1)
                    yield manifest.with_name(f"{utterance}.flac"), text


def load_tokenizer(path, vocab_size):
    tokenizer = spm.SentencePieceProcessor(model_file=str(path))
    ids = (tokenizer.pad_id(), tokenizer.bos_id(), tokenizer.eos_id())
    if ids != (PAD_ID, BOS_ID, EOS_ID) or tokenizer.vocab_size() != vocab_size:
        raise ValueError(f"{path} must have {vocab_size} pieces and pad/bos/eos IDs 0/1/2")
    return tokenizer


class LibriSpeechDataset(Dataset):
    def __init__(self, root, splits, tokenizer_path, vocab_size, limit=None):
        self.examples = list(transcripts(root, splits))
        if limit is not None:
            self.examples = self.examples[:limit]
        if not self.examples:
            raise ValueError("LibriSpeech dataset is empty")
        self.tokenizer = load_tokenizer(tokenizer_path, vocab_size)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        path, text = self.examples[index]
        waveform, sample_rate = sf.read(path, dtype="float32")
        if sample_rate != SAMPLE_RATE or waveform.ndim != 1:
            raise ValueError(f"Expected mono {SAMPLE_RATE} Hz audio in {path}")
        return {
            "utterance_id": path.stem,
            "waveform": torch.from_numpy(waveform),
            "text": text,
            "tokens": torch.tensor(self.tokenizer.encode(text), dtype=torch.long),
        }
