import torch

from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """Train both ASR heads and decode the validation set without references."""

    def __init__(self, decoder, feature_augment, **kwargs):
        super().__init__(**kwargs)
        self.decoder = decoder
        self.feature_augment = feature_augment
        self.accum_steps = self.cfg_trainer.grad_accum_steps
        if self.accum_steps < 1:
            raise ValueError("trainer.grad_accum_steps must be positive")
        self.device_type = torch.device(self.device).type
        self.use_amp = self.cfg_trainer.precision == "bf16" and self.device_type == "cuda"
        if self.use_amp and not torch.cuda.is_bf16_supported():
            raise ValueError("Use trainer.precision=fp32 on GPUs without BF16 support")
        if self.cfg_trainer.precision not in ("fp32", "bf16"):
            raise ValueError("trainer.precision must be fp32 or bf16")

    def process_batch(self, batch, metrics, batch_idx=None, epoch=1):
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)
        batch_size = len(batch["texts"])

        if self.is_train and batch_idx % self.accum_steps == 0:
            self.optimizer.zero_grad(set_to_none=True)
            self.accumulated_examples = 0

        feature_augment = self.feature_augment if self.is_train and self.lr_scheduler.last_epoch > 0 else None
        with torch.autocast(self.device_type, dtype=torch.bfloat16, enabled=self.use_amp):
            batch.update(self.model(**batch, epoch=epoch, feature_augment=feature_augment))
        batch.update(self.criterion(**batch))

        if self.is_train:
            (batch["loss"] * batch_size).backward()
            self.accumulated_examples += batch_size
            if (batch_idx + 1) % self.accum_steps == 0 or batch_idx + 1 == self.epoch_len:
                for parameter in self.model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(self.accumulated_examples)
                metrics.update("grad_norm", self._get_grad_norm())
                self._clip_grad_norm()
                self.optimizer.step()
                self.lr_scheduler.step()
            metric_funcs = self.metrics["train"]
        else:
            batch["predictions"] = self.decoder(**batch)
            metric_funcs = self.metrics["inference"]

        for name in self.config.writer.loss_names:
            metrics.update(name, batch[name].item(), n=batch_size)
        for metric in metric_funcs:
            value, count = metric(**batch)
            metrics.update(metric.name, value, n=count)
        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        if mode != "train":
            self.logger.debug(
                "%s %s | ref=%s | hyp=%s",
                mode, batch["utterance_ids"][0], batch["texts"][0], batch["predictions"][0],
            )
