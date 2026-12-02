from torch.optim.lr_scheduler import LRScheduler


class NoamScheduler(LRScheduler):
    """SpeechBrain Noam schedule, stepped after each optimizer update."""

    def __init__(self, optimizer, warmup_steps, last_epoch=-1):
        if warmup_steps <= 0:
            raise ValueError("warmup_steps must be positive")
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self):
        step = self.last_epoch
        if step == 0:
            return self.base_lrs
        scale = min(step / self.warmup_steps, (self.warmup_steps / step) ** 0.5)
        return [rate * scale for rate in self.base_lrs]
