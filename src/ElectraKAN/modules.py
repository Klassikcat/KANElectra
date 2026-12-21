from collections.abc import Mapping
from typing import Any

import torch
from torch import nn, Tensor, LongTensor
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .kan import KANLinear, LowRankKANLinear


def make_projection(
    in_features: int, out_features: int, kan: Mapping[str, Any] | None
) -> nn.Module:
    """nn.Linear when kan is None, else a low-rank B-spline KAN layer."""
    if kan is None:
        return nn.Linear(in_features, out_features)
    return LowRankKANLinear(in_features, out_features, **dict(kan))


def init_transformer_weights(
    module: nn.Module, initializer_range: float = 0.02
) -> None:
    """Standard BERT/ELECTRA initialization (N(0, 0.02)) while preserving
    LoRA-style zero-init on LowRankKANLinear.up and KANLinear spline init."""
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=initializer_range)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=initializer_range)
        if module.padding_idx is not None:
            module.weight.data[module.padding_idx].zero_()
    elif isinstance(module, nn.LayerNorm):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _apply_init(root: nn.Module) -> None:
    root.apply(init_transformer_weights)
    for m in root.modules():
        if isinstance(m, LowRankKANLinear):
            nn.init.zeros_(m.up.weight)


class ElectraGenerator(nn.Module):
    """
    The generator is discarded after pretraining, so it uses plain
    nn.Linear projections by default (kan=None) and should be smaller
    than the discriminator (1/4 - 1/3 of its hidden size in the paper).
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        vocab_type_size: int,
        embedding_dropout_p: float,
        hidden_dim: int,
        num_heads: int,
        ff_dim: int,
        num_layers: int,
        max_pos_embedding: int,
        kan: Mapping[str, Any] | None = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        assert embedding_dim == hidden_dim, "embedding_dim must equal hidden_dim"
        self.embedding = InputEmbedding(
            vocab_size,
            embedding_dim,
            vocab_type_size,
            embedding_dropout_p,
            max_pos_embedding,
        )
        self.encoder = ElectraEncoder(
            hidden_dim,
            num_heads,
            num_layers,
            0.1,
            ff_dim,
            kan=kan,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.generator = GeneratorOutput(hidden_dim, vocab_size)
        _apply_init(self)

    def forward(
        self,
        input_ids: LongTensor,
        attention_mask: LongTensor,
        token_type_ids: LongTensor,
        select_mask: Tensor | None = None,
    ) -> Tensor:
        """
        Returns log-probabilities. With select_mask (bool, [B, L]) the vocab
        projection runs only on the selected positions and the output is
        [num_selected, vocab]; otherwise [B, L, vocab].
        """
        embeddings = self.embedding(input_ids, token_type_ids)
        seq_out = self.encoder(embeddings, attention_mask)
        if select_mask is not None:
            seq_out = seq_out[select_mask]
        dropouted_seq_output = F.dropout(seq_out, p=0.1, training=self.training)
        return self.generator(dropouted_seq_output)


class GeneratorOutput(nn.Module):
    def __init__(self, hidden: int, vocab_size: int) -> None:
        super().__init__()  # noqa
        self.linear = nn.Linear(hidden, vocab_size)

    def forward(self, x: Tensor) -> Tensor:
        return F.log_softmax(self.linear(x), dim=-1)


class ElectraDiscriminator(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        vocab_type_size: int,
        embedding_dropout_p: float,
        hidden_dim: int,
        num_heads: int,
        ff_dim: int,
        num_layers: int,
        max_pos_embedding: int,
        num_labels: int,
        kan: Mapping[str, Any] | None = None,
        classifier_kan: bool = True,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        assert embedding_dim == hidden_dim, "embedding_dim must equal hidden_dim"
        self.embedding = InputEmbedding(
            vocab_size,
            embedding_dim,
            vocab_type_size,
            embedding_dropout_p,
            max_pos_embedding,
        )
        self.encoder = ElectraEncoder(
            hidden_dim,
            num_heads,
            num_layers,
            0.1,
            ff_dim,
            kan=kan,
            gradient_checkpointing=gradient_checkpointing,
        )
        # Full B-spline KAN head: one curve per (hidden dim -> label) edge,
        # the most directly interpretable layer in the model.
        self.classifier: nn.Module = (
            KANLinear(hidden_dim, num_labels, grid_range=[-3, 3])
            if classifier_kan
            else nn.Linear(hidden_dim, num_labels)
        )
        _apply_init(self)

    def forward(
        self,
        input_ids: LongTensor,
        attention_mask: LongTensor,
        token_type_ids: LongTensor,
    ) -> Tensor:
        embeddings = self.embedding(input_ids, token_type_ids)
        seq_out = self.encoder(embeddings, attention_mask)
        dropouted_seq_output = F.dropout(seq_out, p=0.1, training=self.training)
        return self.classifier(dropouted_seq_output)


class ElectraEncoder(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_layers: int,
        dropout_p: float = 0.1,
        hidden_dim: int | None = None,
        kan: Mapping[str, Any] | None = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if not hidden_dim:
            hidden_dim = dim * 4  # default hidden_dim on paper
        self.gradient_checkpointing = gradient_checkpointing
        self.layers = nn.ModuleList(
            [
                EncoderLayer(dim, num_heads, hidden_dim, dropout_p, kan=kan)
                for _ in range(num_layers)
            ]
        )

    def forward(self, hidden_states: Tensor, mask: Tensor) -> Tensor:
        use_ckpt = (
            self.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
        )
        for layer in self.layers:
            if use_ckpt:
                # Recompute B-spline intermediates in backward instead of
                # keeping them for every layer.
                hidden_states = checkpoint(
                    layer, hidden_states, mask, use_reentrant=False
                )
            else:
                hidden_states = layer(hidden_states, mask)
        return hidden_states


class InputEmbedding(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        vocab_type_size: int,
        embedding_dropout_p: float,
        max_pos_embedding: int,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.positional_embedding = nn.Embedding(max_pos_embedding, embedding_dim)
        self.token_type_embedding = nn.Embedding(vocab_type_size, embedding_dim)
        self.norm = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(embedding_dropout_p)

    def forward(
        self,
        input_ids: LongTensor,
        token_type_ids: LongTensor,
    ) -> Tensor:
        seq_length = input_ids.shape[1]
        position_ids = torch.arange(
            seq_length, dtype=torch.long, device=input_ids.device
        )
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)

        embeddings = (
            self.embedding(input_ids)
            + self.positional_embedding(position_ids)
            + self.token_type_embedding(token_type_ids)
        )
        return self.dropout(self.norm(embeddings))


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        dropout_p: float,
        kan: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        # Q/K/V fused into one projection: one bottleneck + one B-spline
        # evaluation per layer instead of three.
        self.qkv = make_projection(dim, 3 * dim, kan)
        self.fc_out = make_projection(dim, dim, kan)
        self.dropout = nn.Dropout(dropout_p)
        self.dropout_p = dropout_p
        self.num_heads = num_heads
        self.dim = dim

    def forward(self, x: Tensor, attention_mask: Tensor | None) -> Tensor:
        batch_size, length, dim = x.shape
        d_head = dim // self.num_heads

        qkv = self.qkv(x).view(batch_size, length, 3, self.num_heads, d_head)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)  # each [B, H, L, Dh]

        attn_mask = None
        if attention_mask is not None:
            attn_mask = attention_mask[:, None, None, :].bool()  # True = attend

        attention_output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        attention_output = attention_output.transpose(1, 2).reshape(
            batch_size, length, dim
        )
        return self.dropout(self.fc_out(attention_output))


class FeedForward(nn.Module):
    def __init__(self, dim: int, ff_dim: int, dropout_p: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, ff_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(ff_dim, dim)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class EncoderLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        hidden_dim: int,
        dropout_p: float,
        kan: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(dim, num_heads, dropout_p, kan=kan)
        self.ff = FeedForward(dim, hidden_dim, dropout_p)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: Tensor, attention_mask: Tensor) -> Tensor:
        attention_output = self.attn(x, attention_mask)
        add_norm = self.norm1(x + attention_output)
        output = self.ff(add_norm)
        return self.norm2(add_norm + output)
