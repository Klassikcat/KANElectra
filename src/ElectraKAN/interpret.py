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

from collections.abc import Iterator
from typing import TYPE_CHECKING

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
