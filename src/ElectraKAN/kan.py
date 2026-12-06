from collections.abc import Sequence
from typing import cast

import torch
import torch.nn.functional as F


# reference: efficient-kan by @Blealtan
# CODE: https://github.com/Blealtan/efficient-kan


class KANLinear(torch.nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        enable_standalone_scale_spline: bool = True,
        base_activation: type[torch.nn.Module] = torch.nn.SiLU,
        grid_eps: float = 0.02,
        grid_range: Sequence[float] = [-1, 1],
    ) -> None:
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (
                torch.arange(-spline_order, grid_size + spline_order + 1) * h
                + grid_range[0]
            )
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)
        self.grid: torch.Tensor

        self.base_weight = torch.nn.Parameter(
            torch.Tensor(out_features, in_features)
        )
        self.spline_weight = torch.nn.Parameter(
            torch.Tensor(out_features, in_features, grid_size + spline_order)
        )
        if enable_standalone_scale_spline:
            self.spline_scaler = torch.nn.Parameter(
                torch.Tensor(out_features, in_features)
            )

        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation()
        self.grid_eps = grid_eps

        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch.nn.init.xavier_uniform_(self.base_weight, gain=self.scale_base)
        with torch.no_grad():
            noise = (
                (
                    torch.rand(
                        self.grid_size + 1, self.in_features, self.out_features
                    )
                    - 1 / 2
                )
                * self.scale_noise
                / self.grid_size
            )
            self.spline_weight.data.copy_(
                (
                    self.scale_spline
                    if not self.enable_standalone_scale_spline
                    else 1.0
                )
                * self.curve2coeff(
                    self.grid.T[self.spline_order : -self.spline_order],
                    noise,
                )
            )
            if self.enable_standalone_scale_spline:
                torch.nn.init.constant_(self.spline_scaler, self.scale_spline)

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the B-spline bases for the given input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).

        Returns:
            torch.Tensor: B-spline bases tensor of shape \
                (batch_size, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features

        grid: torch.Tensor = (
            self.grid  # type: ignore
        )  # (in_features, grid_size + 2 * spline_order + 1)
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, : -(k + 1)])
                / (grid[:, k:-1] - grid[:, : -(k + 1)])
                * bases[:, :, :-1]
            ) + (
                (grid[:, k + 1 :] - x)
                / (grid[:, k + 1 :] - grid[:, 1:(-k)])
                * bases[:, :, 1:]
            )

        assert bases.size() == (
            x.size(0),
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Compute the coefficients of the curve that interpolates the given
        points.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            y (torch.Tensor): Output tensor of shape \
                (batch_size, in_features, out_features).

        Returns:
            torch.Tensor: Coefficients tensor of shape \
                (out_features, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features
        assert y.size() == (x.size(0), self.in_features, self.out_features)

        A = self.b_splines(x).transpose(
            0, 1
        )  # (in_features, batch_size, grid_size + spline_order)
        B = y.transpose(0, 1)  # (in_features, batch_size, out_features)
        solution = torch.linalg.lstsq(
            A, B
        ).solution  # (in_features, grid_size + spline_order, out_features)
        result = solution.permute(
            2, 0, 1
        )  # (out_features, in_features, grid_size + spline_order)

        assert result.size() == (
            self.out_features,
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return result.contiguous()

    @property
    def scaled_spline_weight(self) -> torch.Tensor:
        if not self.enable_standalone_scale_spline:
            # avoid allocating an (out, in, coeff) copy on every forward
            return self.spline_weight
        return self.spline_weight * self.spline_scaler.unsqueeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Accepts (..., in_features) and returns (..., out_features)."""
        assert x.size(-1) == self.in_features
        leading_shape = x.shape[:-1]
        x = x.reshape(-1, self.in_features)

        base_output = F.linear(self.base_activation(x), self.base_weight)
        # B-spline recursion is computed in fp32: the grid comparisons and
        # divisions lose too much precision in bf16/fp16.
        bases = self.b_splines(x.float()).to(x.dtype)
        spline_output = F.linear(
            bases.view(x.size(0), -1),
            self.scaled_spline_weight.view(self.out_features, -1),
        )
        out = base_output + spline_output
        return out.reshape(*leading_shape, self.out_features)

    @torch.no_grad()
    def edge_curves(
        self, num_points: int = 200
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate every learned edge function phi_{j,i} on the grid range.

        Returns:
            xs: (num_points, in_features) input values per input dim.
            ys: (out_features, in_features, num_points) phi_{j,i}(x).
        """
        lo = self.grid[:, self.spline_order]
        hi = self.grid[:, -self.spline_order - 1]
        steps = torch.linspace(0, 1, num_points, device=self.grid.device)
        xs = lo.unsqueeze(0) + steps.unsqueeze(1) * (hi - lo).unsqueeze(0)
        # Clamp just inside the right edge so the last point has a basis.
        xs = torch.minimum(xs, hi.unsqueeze(0) - 1e-6)
        bases = self.b_splines(xs)  # (P, in, coeff)
        spline = torch.einsum(
            "pic,oic->oip", bases, self.scaled_spline_weight.float()
        )
        base = self.base_weight.float().unsqueeze(-1) * self.base_activation(
            xs
        ).T.unsqueeze(0)
        return xs, base + spline

    @torch.no_grad()
    def edge_importance(self, num_points: int = 200) -> torch.Tensor:
        """Mean |phi_{j,i}| over the grid range. Shape (out, in)."""
        _, ys = self.edge_curves(num_points)
        return ys.abs().mean(-1)

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin: float = 0.01) -> None:
        assert x.dim() == 2 and x.size(1) == self.in_features
        batch = x.size(0)

        splines = self.b_splines(x)  # (batch, in, coeff)
        splines = splines.permute(1, 0, 2)  # (in, batch, coeff)
        orig_coeff = self.scaled_spline_weight  # (out, in, coeff)
        orig_coeff = orig_coeff.permute(1, 2, 0)  # (in, coeff, out)
        unreduced_spline_output = torch.bmm(
            splines, orig_coeff
        )  # (in, batch, out)
        unreduced_spline_output = unreduced_spline_output.permute(
            1, 0, 2
        )  # (batch, in, out)

        # sort each channel individually to collect data distribution
        x_sorted = torch.sort(x, dim=0)[0]
        grid_adaptive = x_sorted[
            torch.linspace(
                0,
                batch - 1,
                self.grid_size + 1,
                dtype=torch.int64,
                device=x.device,
            )
        ]

        uniform_step = (
            x_sorted[-1] - x_sorted[0] + 2 * margin
        ) / self.grid_size
        grid_uniform = (
            torch.arange(
                self.grid_size + 1, dtype=torch.float32, device=x.device
            ).unsqueeze(1)
            * uniform_step
            + x_sorted[0]
            - margin
        )

        grid = (
            self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
        )
        grid = torch.concatenate(
            [
                grid[:1]
                - uniform_step
                * torch.arange(
                    self.spline_order, 0, -1, device=x.device
                ).unsqueeze(1),
                grid,
                grid[-1:]
                + uniform_step
                * torch.arange(
                    1, self.spline_order + 1, device=x.device
                ).unsqueeze(1),
            ],
            dim=0,
        )

        self.grid.copy_(grid.T)  # type: ignore
        self.spline_weight.data.copy_(
            self.curve2coeff(x, unreduced_spline_output)
        )

    def regularization_loss(
        self, regularize_activation: float = 1.0, regularize_entropy: float = 1.0
    ) -> torch.Tensor:
        """
        Compute the regularization loss.

        This is a dumb simulation of the original L1 regularization as
        stated in the paper, since the original one requires computing
        absolutes and entropy from the expanded
        (batch, in_features, out_features) intermediate tensor, which is
        hidden behind the F.linear function if we want an memory
        efficient implementation.

        The L1 regularization is now computed as mean absolute value of the
        spline weights. The authors implementation also includes this term
        in addition to the sample-based regularization.
        """
        l1_fake = self.spline_weight.abs().mean(-1)
        regularization_loss_activation = l1_fake.sum()
        p = l1_fake / (regularization_loss_activation + 1e-12)
        regularization_loss_entropy = -torch.sum(p * torch.log(p + 1e-12))
        return (
            regularize_activation * regularization_loss_activation
            + regularize_entropy * regularization_loss_entropy
        )


class LowRankKANLinear(torch.nn.Module):
    """
    y = W x + b + U * KAN(LayerNorm(V x))

    A dense linear path keeps full-rank capacity, and a B-spline KAN runs
    only inside a rank-r bottleneck. Spline activations and parameters
    shrink from O(in * out) edges to O(r * r) edges, so memory scales with
    r instead of the hidden size.

    The bottleneck input is normalized (LayerNorm without affine), so the
    spline domain stays fixed at grid_range. Every edge curve is then
    plotted on the same axis, and inputs rarely fall outside the grid,
    where B-spline bases are zero.

    U is zero-initialized: at step 0 the layer equals nn.Linear, and the
    spline path is learned on top of it (LoRA-style).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 64,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-3.0, 3.0),
        bias: bool = True,
        scale_noise: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias)
        self.down = torch.nn.Linear(in_features, rank, bias=False)
        self.norm = torch.nn.LayerNorm(rank, elementwise_affine=False)
        self.kan = KANLinear(
            rank,
            rank,
            grid_size=grid_size,
            spline_order=spline_order,
            scale_noise=scale_noise,
            enable_standalone_scale_spline=False,
            grid_range=list(grid_range),
        )
        self.up = torch.nn.Linear(rank, out_features, bias=False)
        torch.nn.init.zeros_(self.up.weight)

    def bottleneck(self, x: torch.Tensor) -> torch.Tensor:
        """The normalized rank-r input the spline edges see."""
        return self.norm(self.down(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.up(self.kan(self.bottleneck(x)))

    def regularization_loss(
        self, regularize_activation: float = 1.0, regularize_entropy: float = 1.0
    ) -> torch.Tensor:
        return self.kan.regularization_loss(
            regularize_activation, regularize_entropy
        )


class KAN(torch.nn.Module):
    def __init__(
        self,
        width: Sequence[int],
        grid: int = 3,
        k: int = 3,
        noise_scale: float = 0.1,
        noise_scale_base: float = 1.0,
        scale_spline: float = 1.0,
        base_fun: type[torch.nn.Module] = torch.nn.SiLU,
        grid_eps: float = 0.02,
        grid_range: Sequence[float] = [-1, 1],
        bias_trainable: bool = True,
    ) -> None:
        super(KAN, self).__init__()
        self.grid_size = grid
        self.spline_order = k
        self.bias_trainable = bias_trainable  # TODO

        self.layers: torch.nn.ModuleList = torch.nn.ModuleList()
        for in_features, out_features in zip(width, width[1:]):
            self.layers.append(
                KANLinear(
                    in_features,
                    out_features,
                    grid_size=grid,
                    spline_order=k,
                    scale_noise=noise_scale,
                    scale_base=noise_scale_base,
                    scale_spline=scale_spline,
                    base_activation=base_fun,
                    grid_eps=grid_eps,
                    grid_range=grid_range,
                )
            )

    def forward(self, x: torch.Tensor, update_grid: bool = False) -> torch.Tensor:
        leading_shape = x.shape[:-1]
        x = x.reshape(-1, x.size(-1))

        for layer in self.layers:
            linear_layer = cast(KANLinear, layer)
            if update_grid:
                linear_layer.update_grid(x)
            x = linear_layer(x)

        return x.reshape(*leading_shape, x.size(-1))

    def regularization_loss(
        self, regularize_activation: float = 1.0, regularize_entropy: float = 1.0
    ) -> torch.Tensor | int:
        return sum(
            cast(KANLinear, layer).regularization_loss(
                regularize_activation, regularize_entropy
            )
            for layer in self.layers
        )
