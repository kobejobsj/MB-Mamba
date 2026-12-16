import math
import torch
from torch import nn
from torch.nn import functional as F


class MambaBlock(nn.Module):
    def __init__(self, width=64, state_size=16, expansion=2, kernel=4):
        super().__init__()
        inner = width * expansion
        self.inner = inner
        self.state_size = state_size
        self.kernel = kernel
        self.norm = nn.RMSNorm(width, eps=1e-05)
        self.in_proj = nn.Linear(width, 2 * inner, bias=False)
        self.conv_weight = nn.Parameter(torch.empty(inner, kernel))
        nn.init.uniform_(
            self.conv_weight, -1 / math.sqrt(kernel), 1 / math.sqrt(kernel)
        )
        self.conv_bias = nn.Parameter(torch.empty(inner))
        nn.init.uniform_(self.conv_bias, -1 / math.sqrt(kernel), 1 / math.sqrt(kernel))
        rank = math.ceil(width / 16)
        self.select = nn.Linear(inner, rank + 2 * state_size, bias=False)
        self.delta = nn.Linear(rank, inner)
        nn.init.uniform_(self.delta.weight, -(rank ** (-0.5)), rank ** (-0.5))
        dt = torch.exp(torch.empty(inner).uniform_(math.log(0.001), math.log(0.1)))
        with torch.no_grad():
            self.delta.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.a_log = nn.Parameter(
            torch.arange(1, state_size + 1).float().log().repeat(inner, 1)
        )
        self.a_log._no_weight_decay = True
        self.direct = nn.Parameter(torch.ones(inner))
        self.direct._no_weight_decay = True
        self.out_proj = nn.Linear(inner, width, bias=False)

    def forward(self, y, return_state=False):
        signal, gate = self.in_proj(self.norm(y)).chunk(2, -1)
        v = F.silu(
            F.conv1d(
                signal.transpose(1, 2),
                self.conv_weight[:, None, :],
                self.conv_bias,
                padding=self.kernel - 1,
                groups=self.inner,
            )[:, :, : y.shape[1]].transpose(1, 2)
        )
        low, b, c = torch.split(
            self.select(v),
            [self.delta.in_features, self.state_size, self.state_size],
            -1,
        )
        dt = F.softplus(self.delta(low))
        a = torch.exp(-dt[..., None] * self.a_log.exp())
        drive = dt[..., None] * b[:, :, None, :] * v[..., None]
        offset = 1
        while offset < y.shape[1]:
            drive = torch.cat(
                [
                    drive[:, :offset],
                    drive[:, offset:] + a[:, offset:] * drive[:, :-offset],
                ],
                1,
            )
            a = torch.cat([a[:, :offset], a[:, offset:] * a[:, :-offset]], 1)
            offset *= 2
        state = drive
        if getattr(self, "audit_zero_state_readout", False):
            state = state * 0
        component = (state * c[:, :, None, :]).sum(-1)
        direct = self.direct * v
        if hasattr(self, "state_gate"):
            component = (
                torch.sigmoid(self.state_gate)
                * component
                / torch.sqrt(component.square().mean(-1, keepdim=True) + 1e-08)
                * torch.sqrt(direct.detach().square().mean(-1, keepdim=True) + 1e-08)
            )
        out = component + direct
        result = y + self.out_proj(out * F.silu(gate))
        if return_state:
            return (result, self.out_proj(component * F.silu(gate)))
        return result
