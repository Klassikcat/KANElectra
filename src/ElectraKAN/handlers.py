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

        self.accuracy = Accuracy(task="multiclass", num_classes=2)
        self.precision = Precision(task="multiclass", num_classes=2)
        self.recall = Recall(task="multiclass", num_classes=2)
        self.f1 = FBetaScore(task="multiclass", num_classes=2, beta=1.0)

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

    def _shared_step(self, batch: Batch, stage: str) -> None:
        masked_input_ids, attention_mask, token_type_ids, input_ids = batch
        training = stage == "train"
        mask = self.locate_mask(masked_input_ids)
        has_masked = bool(mask.any())

        if training:
            generator_optimizer, discriminator_optimizer = cast(
                list[torch.optim.Optimizer], self.optimizers()
            )

        # 1) Generator: logits only on masked positions ([M, vocab], not
        #    [B, L, vocab]). Its graph is freed by backward before the
        #    discriminator runs, so both graphs never sit in memory at once.
        if has_masked:
            gen_log_probs = self.generator(
                masked_input_ids, attention_mask, token_type_ids, select_mask=mask
            )
            generator_loss = F.nll_loss(gen_log_probs, input_ids[mask])
            if training:
                self.manual_backward(generator_loss)
                generator_optimizer.step()
                generator_optimizer.zero_grad()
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

        # 2) Discriminator on (original tokens with masked ones replaced).
        replaced = input_ids.clone()
        replaced[mask] = sampled
        labels = self.create_discriminator_labels(input_ids, replaced)
        discriminator_logits = self.discriminator(
            replaced, attention_mask, token_type_ids
        )
        valid = attention_mask.bool()  # ignore [PAD]
        logits_valid = discriminator_logits[valid]
        labels_valid = labels[valid]
        discriminator_loss = F.cross_entropy(logits_valid, labels_valid)

        loss = discriminator_loss
        if self.kan_reg_weight > 0:
            reg = self.kan_regularization_loss()
            self.log(f"{stage}_kan_reg", reg.detach(), on_epoch=True)
            loss = loss + self.kan_reg_weight * reg

        if training:
            self.manual_backward(loss)
            discriminator_optimizer.step()
            discriminator_optimizer.zero_grad()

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

        preds = torch.argmax(logits_valid.detach(), dim=-1)
        self.log(f"{stage}_accuracy", self.accuracy(preds, labels_valid), on_epoch=True)
        self.log(
            f"{stage}_precision", self.precision(preds, labels_valid), on_epoch=True
        )
        self.log(f"{stage}_recall", self.recall(preds, labels_valid), on_epoch=True)
        self.log(
            f"{stage}_f1",
            self.f1(preds, labels_valid),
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

    def configure_optimizers(
        self,
    ) -> tuple[list[torch.optim.Optimizer], list[torch.optim.lr_scheduler.LRScheduler]]:
        generator_optimizer = torch.optim.Adam(
            self.generator.parameters(), lr=self.config.generator_lr
        )
        discriminator_optimizer = torch.optim.Adam(
            self.discriminator.parameters(), lr=self.config.discriminator_lr
        )
        return [generator_optimizer, discriminator_optimizer], []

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
