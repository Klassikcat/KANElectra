import math
import torch
from collections.abc import Mapping
from typing import cast

from torch import Tensor
import torch.nn.functional as F
import lightning.pytorch as pl
from torchmetrics.classification import Accuracy, Precision, Recall, FBetaScore
from omegaconf import DictConfig
from .modules import ElectraGenerator, ElectraDiscriminator
from .kan import KANLinear


Batch = tuple[Tensor, Tensor, Tensor, Tensor]


class ElectraModel(pl.LightningModule):
    def __init__(self, config: DictConfig) -> None:
        super(ElectraModel, self).__init__()
        self.generator = ElectraGenerator(**config.generator)
        self.discriminator = ElectraDiscriminator(**config.discriminator)
        self.config = config
        self.automatic_optimization = False
        # Sparsity regularization on discriminator spline weights
        # (L1 + entropy, as in the KAN paper). 0 disables it.
        self.kan_reg_weight = float(config.get("kan_reg_weight", 0.0))
        self.weight_decay = float(config.get("weight_decay", 0.01))
        self.grad_clip_val = float(config.get("grad_clip_val", 1.0))
        self.warmup_steps = int(config.get("warmup_steps", 2000))

        # Binary metrics evaluate class 1 (replaced token) detection directly;
        # multiclass default (micro average) equals accuracy and masks collapse.
        self.accuracy = Accuracy(task="binary", ignore_index=-100)
        self.precision = Precision(task="binary", ignore_index=-100)
        self.recall = Recall(task="binary", ignore_index=-100)
        self.f1 = FBetaScore(task="binary", beta=1.0, ignore_index=-100)

    def locate_mask(self, input_ids: Tensor) -> Tensor:
        return input_ids == self.config.mask_token_id

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        token_type_ids: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Inference: returns (replaced_input_ids, discriminator_logits)."""
        mask = self.locate_mask(input_ids)
        if input_ids.device.type == "xla":
            gen_log_probs = self.generator(
                input_ids, attention_mask, token_type_ids, select_mask=None
            )
            sampled = self.sample_static(gen_log_probs)
            replaced = torch.where(mask, sampled, input_ids)
        else:
            gen_log_probs = self.generator(
                input_ids, attention_mask, token_type_ids, select_mask=mask
            )
            sampled = self.sample(gen_log_probs)
            replaced = input_ids.clone()
            replaced[mask] = sampled
        return replaced, self.discriminator(replaced, attention_mask, token_type_ids)

    @staticmethod
    @torch.no_grad()
    def sample(gen_log_probs: Tensor) -> Tensor:
        """Sample one token per masked position from [M, vocab] log-probs."""
        if gen_log_probs.numel() == 0:
            return gen_log_probs.new_zeros(0, dtype=torch.long)
        probs = gen_log_probs.detach().float().exp()
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    @staticmethod
    @torch.no_grad()
    def sample_static(gen_log_probs: Tensor) -> Tensor:
        """Static-shape categorical sampling via Gumbel-Max (XLA/TPU-friendly)."""
        u = torch.rand_like(gen_log_probs, dtype=torch.float32).clamp_(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u))
        return (gen_log_probs.detach().float() + gumbel).argmax(dim=-1)

    def _shared_step(self, batch: Batch, stage: str) -> None:
        masked_input_ids, attention_mask, token_type_ids, input_ids = batch
        training = stage == "train"
        mask = self.locate_mask(masked_input_ids)
        is_xla = masked_input_ids.device.type == "xla"

        if training:
            generator_optimizer, discriminator_optimizer = cast(
                list[torch.optim.Optimizer], self.optimizers()
            )
            schedulers = self.lr_schedulers()
            generator_scheduler, discriminator_scheduler = (
                cast(list[torch.optim.lr_scheduler.LRScheduler], schedulers)
                if isinstance(schedulers, list) and len(schedulers) == 2
                else (None, None)
            )

        # 1) Generator forward/backward (freed before discriminator runs).
        #    On XLA/TPU, keep static [B, L, V] shapes to avoid per-step recompilation.
        if is_xla:
            gen_log_probs = self.generator(
                masked_input_ids, attention_mask, token_type_ids, select_mask=None
            )
            masked_targets = torch.where(
                mask, input_ids, torch.full_like(input_ids, -100)
            )
            nll_sum = F.nll_loss(
                gen_log_probs.reshape(-1, gen_log_probs.size(-1)),
                masked_targets.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            generator_loss = nll_sum / mask.sum().clamp(min=1)
            if training:
                self.manual_backward(generator_loss)
                if self.grad_clip_val > 0:
                    self.clip_gradients(
                        generator_optimizer,
                        gradient_clip_val=self.grad_clip_val,
                        gradient_clip_algorithm="norm",
                    )
                generator_optimizer.step()
                generator_optimizer.zero_grad()
                if generator_scheduler is not None:
                    generator_scheduler.step()
            self.log(
                f"{stage}_generator_loss",
                generator_loss.detach(),
                on_step=True,
                on_epoch=True,
                prog_bar=True,
            )
            sampled = self.sample_static(gen_log_probs)
            del gen_log_probs, generator_loss
            replaced = torch.where(mask, sampled, input_ids)
        else:
            has_masked = bool(mask.any())
            if has_masked:
                gen_log_probs = self.generator(
                    masked_input_ids, attention_mask, token_type_ids, select_mask=mask
                )
                generator_loss = F.nll_loss(gen_log_probs, input_ids[mask])
                if training:
                    self.manual_backward(generator_loss)
                    if self.grad_clip_val > 0:
                        self.clip_gradients(
                            generator_optimizer,
                            gradient_clip_val=self.grad_clip_val,
                            gradient_clip_algorithm="norm",
                        )
                    generator_optimizer.step()
                    generator_optimizer.zero_grad()
                    if generator_scheduler is not None:
                        generator_scheduler.step()
                self.log(
                    f"{stage}_generator_loss",
                    generator_loss.detach(),
                    on_step=True,
                    on_epoch=True,
                    prog_bar=True,
                )
                sampled = self.sample(gen_log_probs)
                del gen_log_probs, generator_loss
            else:
                sampled = input_ids.new_zeros(0)

            replaced = input_ids.clone()
            replaced[mask] = sampled

        # 2) Discriminator on (original tokens with masked ones replaced).
        labels = self.create_discriminator_labels(input_ids, replaced)
        discriminator_logits = self.discriminator(
            replaced, attention_mask, token_type_ids
        )
        valid = attention_mask.bool()  # ignore [PAD]
        if is_xla:
            disc_targets = torch.where(valid, labels, torch.full_like(labels, -100))
            discriminator_loss = F.cross_entropy(
                discriminator_logits.reshape(-1, 2),
                disc_targets.reshape(-1),
                ignore_index=-100,
            )
            preds = torch.argmax(discriminator_logits.detach(), dim=-1).reshape(-1)
            metric_targets = disc_targets.reshape(-1)
        else:
            logits_valid = discriminator_logits[valid]
            labels_valid = labels[valid]
            discriminator_loss = F.cross_entropy(logits_valid, labels_valid)
            preds = torch.argmax(logits_valid.detach(), dim=-1)
            metric_targets = labels_valid

        loss = discriminator_loss
        if self.kan_reg_weight > 0:
            reg = self.kan_regularization_loss()
            self.log(f"{stage}_kan_reg", reg.detach(), on_epoch=True)
            loss = loss + self.kan_reg_weight * reg

        if training:
            self.manual_backward(loss)
            if self.grad_clip_val > 0:
                self.clip_gradients(
                    discriminator_optimizer,
                    gradient_clip_val=self.grad_clip_val,
                    gradient_clip_algorithm="norm",
                )
            discriminator_optimizer.step()
            discriminator_optimizer.zero_grad()
            if discriminator_scheduler is not None:
                discriminator_scheduler.step()

        self.log(
            f"{stage}_discriminator_loss",
            discriminator_loss.detach(),
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        if stage == "val":
            # Monitored by ModelCheckpoint. The discriminator is the model
            # kept after pretraining.
            self.log("val_loss", discriminator_loss.detach(), on_epoch=True)

        self.log(f"{stage}_accuracy", self.accuracy(preds, metric_targets), on_epoch=True)
        self.log(
            f"{stage}_precision", self.precision(preds, metric_targets), on_epoch=True
        )
        self.log(f"{stage}_recall", self.recall(preds, metric_targets), on_epoch=True)
        self.log(
            f"{stage}_f1",
            self.f1(preds, metric_targets),
            on_epoch=True,
            prog_bar=True,
            on_step=training,
        )

    def training_step(self, batch: Batch, batch_idx: int) -> None:
        self._shared_step(batch, "train")

    @torch.no_grad()
    def validation_step(self, batch: Batch, batch_idx: int) -> None:
        self._shared_step(batch, "val")

    @torch.no_grad()
    def test_step(self, batch: Batch, batch_idx: int) -> None:
        self._shared_step(batch, "test")

    def kan_regularization_loss(self) -> Tensor:
        # Covers the classifier head and the spline inside every
        # LowRankKANLinear (each holds a KANLinear).
        terms = [
            m.regularization_loss()
            for m in self.discriminator.modules()
            if isinstance(m, KANLinear)
        ]
        if not terms:
            return torch.zeros((), device=self.device)
        return torch.stack(terms).sum()

    def _adamw_param_groups(
        self, module: torch.nn.Module
    ) -> list[dict[str, object]]:
        decay, no_decay = [], []
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim < 2 or name.endswith(".bias") or "norm" in name:
                no_decay.append(param)
            else:
                decay.append(param)
        return [
            {"params": decay, "weight_decay": self.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def _build_scheduler(
        self, optimizer: torch.optim.Optimizer, total_steps: int
    ) -> torch.optim.lr_scheduler.LambdaLR:
        warmup = min(self.warmup_steps, max(1, total_steps // 10))
        min_lr_ratio = 0.05

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(max(1, warmup))
            if total_steps <= warmup:
                return 1.0
            progress = min(
                1.0, float(step - warmup) / float(max(1, total_steps - warmup))
            )
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def configure_optimizers(
        self,
    ) -> tuple[list[torch.optim.Optimizer], list[torch.optim.lr_scheduler.LRScheduler]]:
        generator_optimizer = torch.optim.AdamW(
            self._adamw_param_groups(self.generator),
            lr=self.config.generator_lr,
            betas=(0.9, 0.999),
            eps=1e-6,
        )
        discriminator_optimizer = torch.optim.AdamW(
            self._adamw_param_groups(self.discriminator),
            lr=self.config.discriminator_lr,
            betas=(0.9, 0.999),
            eps=1e-6,
        )
        est_steps = getattr(self.trainer, "estimated_stepping_batches", 0)
        total_steps = (
            int(est_steps)
            if isinstance(est_steps, (int, float)) and math.isfinite(est_steps) and est_steps > 0
            else max(self.warmup_steps * 10, 10000)
        )
        generator_scheduler = self._build_scheduler(generator_optimizer, total_steps)
        discriminator_scheduler = self._build_scheduler(
            discriminator_optimizer, total_steps
        )
        return (
            [generator_optimizer, discriminator_optimizer],
            [generator_scheduler, discriminator_scheduler],
        )

    def on_save_checkpoint(self, checkpoint: dict[str, object]) -> None:
        checkpoint["generator_state_dict"] = self.generator.state_dict()
        checkpoint["discriminator_state_dict"] = self.discriminator.state_dict()

    def on_load_checkpoint(self, checkpoint: dict[str, object]) -> None:
        generator_state = cast(
            Mapping[str, torch.Tensor], checkpoint["generator_state_dict"]
        )
        discriminator_state = cast(
            Mapping[str, torch.Tensor], checkpoint["discriminator_state_dict"]
        )
        self.generator.load_state_dict(generator_state)
        self.discriminator.load_state_dict(discriminator_state)

    @staticmethod
    def create_discriminator_labels(
        input_ids: Tensor, replaced_input_ids: Tensor
    ) -> Tensor:
        """1 where the generator's sample differs from the original token."""
        return (input_ids != replaced_input_ids).long()
