import argparse
from pathlib import Path

import sentencepiece as spm

from src.datasets.librispeech import BOS_ID, EOS_ID, PAD_ID, TRAIN_SPLITS, transcripts


def main():
    parser = argparse.ArgumentParser(description="Train a tokenizer on LibriSpeech transcripts")
    parser.add_argument("--root", type=Path, default=Path("data/LibriSpeech"))
    parser.add_argument("--output", type=Path, default=Path("data/tokenizer.model"))
    parser.add_argument("--vocab-size", type=int, default=5000)
    parser.add_argument("--splits", nargs="+", default=TRAIN_SPLITS, choices=TRAIN_SPLITS)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as target:
        try:
            spm.SentencePieceTrainer.train(
                sentence_iterator=(text for _, text in transcripts(args.root, args.splits)),
                model_writer=target,
                model_type="unigram",
                vocab_size=args.vocab_size,
                character_coverage=1.0,
                pad_id=PAD_ID,
                bos_id=BOS_ID,
                eos_id=EOS_ID,
                unk_id=3,
                shuffle_input_sentence=False,
            )
        except BaseException:
            target.close()
            args.output.unlink()
            raise


if __name__ == "__main__":
    main()
