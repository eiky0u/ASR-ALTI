# ASR-ALTI

Speech recognition on LibriSpeech with a Transformer or Conformer encoder, a
Transformer decoder, and an auxiliary CTC head. The project follows the
Blinorot template and the AVSS example: top-level training and inference scripts,
Hydra experiment configs in `src/configs`, and task-specific components in `src`.

## Installation

Use Python 3.10–3.12. For GPU training, install a CUDA build of PyTorch and
TorchAudio 2.6.0 appropriate for your machine.

```bash
pip install -r requirements.txt
```

## LibriSpeech

Download and extract the [OpenSLR archives](https://www.openslr.org/12/)
into one directory. Set `data_root` to the directory that directly contains
the split directories. The defaults use this layout:

```text
data/LibriSpeech/
  train-clean-100/
  train-clean-360/
  train-other-500/
  dev-clean/
  dev-other/
  test-clean/
  test-other/
```

Prepare a shared 5,000-piece unigram tokenizer from training transcripts.

```bash
python -m src.datasets.train_tokenizer --root data/LibriSpeech --output data/tokenizer.model
```

You can also supply an existing SentencePiece model via `tokenizer_path`.
The configured vocabulary size must match the model. IDs 0, 1, and 2 are
reserved for pad/CTC blank, BOS, and EOS respectively.

## Training

```bash
python train.py -cn=train_transformer
python train.py -cn=train_conformer
```

The models, feature extraction, augmentation, loss, scheduling, and decoding
are implemented here using PyTorch and TorchAudio. The SpeechBrain recipes
specify the protocol and hyperparameters.

Both runs use 80-bin log-mel features, global normalization,
mean-filled time and frequency masks with time warping, Adam with Noam warmup
(25,000 optimizer updates), and a joint loss
`0.3 × CTC + 0.7 × seq2seq KL divergence`. Set
`loss_function.label_smoothing` to enable decoder label smoothing.
Both configs use the same optimization, augmentation, and data settings.
The active augmentation policy consists of feature masking and warping.

The model configs follow the SpeechBrain Transformer and Small Conformer
architectures (512 and 144 hidden dimensions respectively). The trainer uses
one device with fixed-size batches and gradient accumulation. The default effective batch size is
16 × 8 = 128. CUDA training uses BF16 by default. Set
`trainer.precision=fp32` for GPUs without BF16 support.

Validation reports corpus WER and CER as fractions using CTC greedy decoding on
`dev-clean` and `dev-other`. The best checkpoint is selected by
`dev-clean` WER. Logs and checkpoints are written to `saved/<run_name>/`.
External logging is optional, with `writer=wandb` or `writer=cometml`.

```bash
python train.py -cn=train_conformer data_root=/datasets/LibriSpeech writer.run_name=conformer_s1 trainer.seed=1
python train.py -cn=train_conformer data_root=/datasets/LibriSpeech writer.run_name=conformer_s1 trainer.seed=1 trainer.resume_from=checkpoint-epoch5.pth
```

The one-batch check uses two items each from `train-clean-100`, `dev-clean`,
and `dev-other`, with a single optimizer update.

```bash
python train.py -cn=onebatchtest model=conformer trainer.device=cpu
```

## Inference

```bash
python inference.py model=conformer inferencer.from_pretrained=saved/conformer/model_best.pth inferencer.save_path=conformer
```

Inference evaluates `test-clean` and `test-other`, writing per-utterance
predictions and corpus WER/CER to `data/saved/<save_path>/`. The default
decoder generates a CTC prefix beam and rescores candidates with the
attention decoder. It uses acoustic scores from both trained heads. Use `decoder=ctc` for the same greedy decoding as in validation.
Pass the tokenizer and model overrides used in training if they differ
from the defaults.

## ALTI

Run encoder attribution on a mono 16 kHz utterance and a training checkpoint.
Repeat `--checkpoint` to compare the two architectures on the same audio.

```bash
python -m src.alti.cli --audio utterance.wav --checkpoint saved/transformer/model_best.pth --checkpoint saved/conformer/model_best.pth
```

## References

- [Blinorot PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template)
- [AVSS project](https://github.com/eiky0u/AVSS-Project)
- [SpeechBrain LibriSpeech Transformer and Conformer recipes](https://github.com/speechbrain/speechbrain/tree/develop/recipes/LibriSpeech/ASR/transformer)
- [ALTI](https://aclanthology.org/2022.emnlp-main.595/)
