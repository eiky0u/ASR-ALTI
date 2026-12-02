"""Run encoder attribution on a mono LibriSpeech-style utterance."""

import argparse
import hashlib
import json
from pathlib import Path

import soundfile as sf
import torch
from hydra.utils import instantiate

from src.alti.adapters.asr import analyze_encoder
from src.alti.rollout import rollouts
from src.datasets.librispeech import SAMPLE_RATE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True, type=Path, help="Mono 16 kHz WAV or FLAC")
    parser.add_argument("--checkpoint", required=True, type=Path, action="append")
    parser.add_argument("--output", type=Path, default=Path("outputs/alti"))
    args = parser.parse_args()

    samples, rate = sf.read(args.audio, dtype="float32")
    if samples.ndim != 1 or rate != SAMPLE_RATE or not len(samples):
        parser.error("Expected nonempty mono 16 kHz audio")
    audio = torch.from_numpy(samples)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        "audio": str(args.audio),
        "sha256": hashlib.sha256(args.audio.read_bytes()).hexdigest(),
        "seconds": len(audio) / rate,
        "sample_rate": rate,
        "models": {},
    }
    for path in args.checkpoint:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = instantiate(checkpoint["config"]["model"])
        kind = model.encoder_module
        if kind in summary["models"]:
            parser.error(f"One checkpoint per architecture is supported ({kind})")
        model.load_state_dict(checkpoint["state_dict"])
        matrices, diagnostics = analyze_encoder(model, audio)
        convolution = matrices.get("convolution")
        results = rollouts(
            matrices["attention"].double(),
            None if convolution is None else convolution.double(),
        )
        torch.save({**matrices, **results}, args.output / f"{kind}.pt")
        layers, frames, _ = results["full"].shape
        grid = torch.arange(frames)
        distance = (grid[:, None] - grid).abs()
        summary["models"][kind] = {
            "checkpoint": str(path),
            "layers": layers,
            "frames": frames,
            "mean_distance_frames": {
                key: (results[key][-1] * distance).sum(-1).mean().item()
                for key in ("full", "attention_only", "convolution_only")
            },
            "path_mass": {
                key: results[key][-1].sum(-1).mean().item()
                for key in ("stationary", "attention_paths", "convolution_paths", "mixed_paths")
            },
            "checks": diagnostics,
        }

    output = args.output / "summary.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
