import math
from torch.optim.lr_scheduler import _LRScheduler


class LinearWarmupCosineAnnealingLR(_LRScheduler):
    def __init__(self, optimizer, warmup_steps, decay_until_step, max_lr, min_lr, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.decay_until_step = decay_until_step
        self.max_lr = max_lr
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch
        if step < self.warmup_steps:
            scale = float(step + 1) / float(max(1, self.warmup_steps))
            return [self.max_lr * scale for _ in self.base_lrs]
        if step >= self.decay_until_step:
            return [self.min_lr for _ in self.base_lrs]
        progress = float(step - self.warmup_steps) / float(max(1, self.decay_until_step - self.warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        lr = self.min_lr + (self.max_lr - self.min_lr) * cosine
        return [lr for _ in self.base_lrs]
