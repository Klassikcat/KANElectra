"""
Helpers to inspect the learned B-spline edge functions.

Typical use (notebook):

    from ElectraKAN.interpret import kan_layers, top_edges, plot_edges
    layers = dict(kan_layers(model.discriminator))
    head = layers["classifier"]           # hidden dim -> {original, replaced}
    edges = top_edges(head, k=12)
    plot_edges(head, edges)

For a LowRankKANLinear the spline edges live in the rank-r bottleneck.
`bottleneck_loadings` shows which input (hidden) dims feed a bottleneck unit,
so an edge can be traced back to the hidden dims.
"""

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from .kan import KANLinear, LowRankKANLinear

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def kan_layers(model: nn.Module) -> Iterator[tuple[str, KANLinear]]:
    """Yield (name, KANLinear) for every spline layer in the model."""
    for name, module in model.named_modules():
        if isinstance(module, KANLinear):
            yield name, module


@torch.no_grad()
def top_edges(layer: KANLinear, k: int = 16) -> list[tuple[int, int, float]]:
    """The k edges (out_idx, in_idx, importance) with the largest mean |phi|."""
    importance = layer.edge_importance()
    values, flat = importance.flatten().topk(min(k, importance.numel()))
    n_in = importance.size(1)
    return [
        (int(i) // n_in, int(i) % n_in, float(v))
        for i, v in zip(flat.tolist(), values.tolist())
    ]


@torch.no_grad()
def bottleneck_loadings(
    layer: LowRankKANLinear, unit: int, k: int = 10
) -> list[tuple[int, float]]:
    """Top-k input dims (index, weight) feeding bottleneck unit `unit`."""
    weights = layer.down.weight[unit]
    _, idx = weights.abs().topk(min(k, weights.numel()))
    return [(int(i), float(weights[i])) for i in idx.tolist()]


def plot_edges(
    layer: KANLinear,
    edges: list[tuple[int, int, float]],
    num_points: int = 200,
    cols: int = 4,
) -> "Figure":
    """Plot phi_{out,in}(x) for the given edges. Requires matplotlib."""
    import matplotlib.pyplot as plt

    xs, ys = layer.edge_curves(num_points)
    xs, ys = xs.cpu(), ys.cpu()
    rows = (len(edges) + cols - 1) // cols
    fig, axes = plt.subplots(
        rows, cols, figsize=(3 * cols, 2.4 * rows), squeeze=False
    )
    for ax, (o, i, score) in zip(axes.flat, edges):
        ax.plot(xs[:, i], ys[o, i])
        ax.set_title(f"in {i} -> out {o}  ({score:.3f})", fontsize=9)
    for ax in list(axes.flat)[len(edges):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


@torch.no_grad()
def explain_token(
    classifier: KANLinear,
    hidden: torch.Tensor,
    top_k: int = 8,
) -> list[tuple[int, float, float]]:
    """
    Exact per-dimension attribution for a single token's discriminator decision.

    Computes the exact contribution of each hidden dim i to
    `logit(replaced) - logit(original)`:
        contrib_i = phi_{1,i}(h_i) - phi_{0,i}(h_i)
    where sum_i contrib_i == (classifier(hidden)[1] - classifier(hidden)[0]).

    Returns top-k `(dim_idx, h_val, contrib)` sorted by |contrib| descending.
    """
    h = hidden.detach().float().reshape(1, -1)
    assert h.size(1) == classifier.in_features
    assert classifier.out_features == 2

    bases = classifier.b_splines(h)  # (1, in, coeff)
    spline = torch.einsum(
        "bic,oic->oi", bases, classifier.scaled_spline_weight.float()
    )  # (2, in)
    base = classifier.base_weight.float() * classifier.base_activation(h)  # (2, in)
    phi = base + spline  # (2, in)
    diff = phi[1] - phi[0]  # (in,)

    k = min(top_k, diff.numel())
    _, idx = diff.abs().topk(k)
    return [
        (int(i), float(h[0, i].item()), float(diff[i].item()))
        for i in idx.tolist()
    ]


@torch.no_grad()
def max_activating_contexts(
    discriminator: nn.Module,
    dataloader: Iterable[tuple[torch.Tensor, ...]],
    tokenizer: Any,
    dims: list[int],
    max_batches: int = 20,
    top_k: int = 5,
    window: int = 4,
    device: torch.device | str | None = None,
) -> dict[int, list[tuple[float, str, str]]]:
    """
    Find the top-k tokens & surrounding contexts with largest |h[dim]| for each
    requested hidden dimension, linking abstract B-spline dims to readable text.
    """
    if device is None:
        device = next(discriminator.parameters()).device
    discriminator.eval()

    # Keep top_k entries per dim as (abs_val, signed_val, token_str, context_str)
    top: dict[int, list[tuple[float, float, str, str]]] = {d: [] for d in dims}
    dim_idx = torch.tensor(dims, dtype=torch.long, device=device)

    for b_idx, batch in enumerate(dataloader):
        if b_idx >= max_batches:
            break
        # Handle both (masked, attn, ttype, orig) and (input_ids, attn, ttype)
        if len(batch) == 4:
            _, attn_mask, token_type_ids, input_ids = batch
        else:
            input_ids, attn_mask, token_type_ids = batch[:3]

        input_ids = input_ids.to(device)
        attn_mask = attn_mask.to(device)
        token_type_ids = token_type_ids.to(device)

        emb = discriminator.embedding(input_ids, token_type_ids)
        hidden = discriminator.encoder(emb, attn_mask)  # [B, L, D]
        selected = hidden.index_select(-1, dim_idx).float()  # [B, L, K]
        valid = attn_mask.bool()

        ids_cpu = input_ids.cpu().tolist()
        for k_pos, d in enumerate(dims):
            vals = selected[:, :, k_pos].masked_fill(~valid, 0.0)
            flat_abs = vals.abs().reshape(-1)
            take = min(top_k, int(valid.sum().item()))
            if take == 0:
                continue
            cand_abs, cand_flat = flat_abs.topk(take)
            seq_len = vals.size(1)
            for abs_v, f_i in zip(cand_abs.tolist(), cand_flat.tolist()):
                if abs_v == 0.0:
                    continue
                b_i, pos = divmod(f_i, seq_len)
                signed_v = float(vals[b_i, pos].item())
                tok_id = ids_cpu[b_i][pos]
                tok_str = tokenizer.convert_ids_to_tokens([tok_id])[0]
                lo = max(0, pos - window)
                hi = min(seq_len, pos + window + 1)
                ctx_toks = tokenizer.convert_ids_to_tokens(ids_cpu[b_i][lo:hi])
                ctx_toks[pos - lo] = f"[{ctx_toks[pos - lo]}]"
                ctx_str = " ".join(ctx_toks)
                top[d].append((abs_v, signed_v, tok_str, ctx_str))
            top[d].sort(key=lambda x: x[0], reverse=True)
            top[d] = top[d][:top_k]

    return {
        d: [(signed_v, tok, ctx) for _, signed_v, tok, ctx in entries]
        for d, entries in top.items()
    }


@torch.no_grad()
def kan_nonlinearity_ratio(
    discriminator: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    token_type_ids: torch.Tensor,
) -> list[tuple[str, float]]:
    """
    Measure ||U * KAN(LN(Vx))|| / ||Wx + b|| for each LowRankKANLinear layer
    on a sample batch, showing which layers rely most on B-spline nonlinearity.
    """
    discriminator.eval()
    ratios: list[tuple[str, float]] = []
    handles = []

    def make_hook(layer_name: str):
        def hook(module: LowRankKANLinear, args: tuple[torch.Tensor, ...], _out: torch.Tensor):
            x = args[0]
            lin_norm = module.linear(x).float().norm().item()
            kan_norm = module.up(module.kan(module.bottleneck(x))).float().norm().item()
            ratios.append((layer_name, kan_norm / (lin_norm + 1e-12)))
        return hook

    for name, module in discriminator.named_modules():
        if isinstance(module, LowRankKANLinear):
            handles.append(module.register_forward_hook(make_hook(name)))

    try:
        discriminator(input_ids, attention_mask, token_type_ids)
    finally:
        for h in handles:
            h.remove()

    return ratios
