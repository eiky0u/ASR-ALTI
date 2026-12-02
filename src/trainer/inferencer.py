import json

import torch
from tqdm.auto import tqdm

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Inferencer(BaseTrainer):
    """Compute corpus error rates and write one JSONL record per utterance."""

    def __init__(self, model, config, device, dataloaders, save_path, decoder, metrics):
        self.model = model
        self.cfg_trainer = config.inferencer
        self.device = device
        self.dataloaders = dataloaders
        self.save_path = save_path
        self.decoder = decoder
        self.metrics = metrics["inference"]
        self._from_pretrained(self.cfg_trainer.from_pretrained)

    @torch.inference_mode()
    def run_inference(self):
        self.model.eval()
        reports = {}
        for split, dataloader in self.dataloaders.items():
            tracker = MetricTracker(*(metric.name for metric in self.metrics))
            with (self.save_path / f"{split}.jsonl").open("w", encoding="utf-8") as output:
                for batch in tqdm(dataloader, desc=split):
                    batch = self.move_batch_to_device(batch)
                    batch.update(self.model(batch["waveforms"], batch["waveform_lengths"]))
                    batch["predictions"] = self.decoder(**batch)
                    for metric in self.metrics:
                        value, count = metric(**batch)
                        tracker.update(metric.name, value, n=count)
                    for utterance, text, prediction in zip(
                        batch["utterance_ids"], batch["texts"], batch["predictions"]
                    ):
                        record = {"id": utterance, "reference": text, "prediction": prediction}
                        output.write(json.dumps(record, ensure_ascii=False) + "\n")
            reports[split] = tracker.result()
        return reports

    def _log_batch(self, batch_idx, batch, mode="train"):
        pass
