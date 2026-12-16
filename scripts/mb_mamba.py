"""MB-Mamba reference implementation for fixed-length battery windows.

Run python scripts/mb_mamba.py for a synthetic forward/backward check.
Requires PyTorch >= 2.4. Inputs [batch, time, 4] contain elapsed seconds,
terminal voltage (V), current (A, positive on charge), and cell temperature
(deg C). Targets are fractional SOH. Use finite, time-ordered windows.

The default local ECM, noise scales and initial belief are illustrative.
Calibrate them on training cells before fitting. The earlier neural-only
examples under checkpoints/ have a different architecture.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ECM:
    capacity_ah: float = 2.0
    efficiency: float = 1.0
    r0: float = 0.04
    r1: float = 0.02
    tau_s: float = 40.0
    ocv_intercept: float = 3.0
    ocv_slope: float = 1.2
    temp_coeff: float = -0.0003
    reference_temp: float = 25.0
    voltage_sd: float = 0.02
    soh_sd: float = 0.02
    process_sd: tuple = (0.002, 0.001)
    initial_mean: tuple = (0.0, 0.0, -0.1)  # logit SOC, polarization, log SOH
    initial_sd: tuple = (0.6, 0.03, 0.15)

    def voltage(self, state, current, temp):
        r, p, _ = state.unbind(-1)
        ocv = self.ocv_intercept + self.ocv_slope * r.sigmoid()
        return (
            ocv + self.temp_coeff * (temp - self.reference_temp) + current * self.r0 + p
        )

    def predict(self, mean, cov, dq, dt, current, temp):
        # Local linear OCV and locally constant RC parameters.
        r, p, a = mean.unbind(-1)
        z = r.sigmoid()
        dz = self.efficiency * dq / (self.capacity_ah * a.exp())
        raw = z + dz
        zn = raw.clamp(1e-5, 1 - 1e-5)
        decay = torch.exp(-dt / self.tau_s)
        pn = decay * p + (1 - decay) * self.r1 * current
        prior = torch.stack((torch.logit(zn), pn, a), -1)
        inv = ((raw > 1e-5) & (raw < 1 - 1e-5)) / (zn * (1 - zn))
        zero, one = torch.zeros_like(r), torch.ones_like(r)
        jac = torch.stack(
            (inv * z * (1 - z), zero, -inv * dz, zero, decay, zero, zero, zero, one), -1
        ).reshape(-1, 3, 3)
        noise = mean.new_tensor((*self.process_sd, 0.0)).square().diag()
        pred_cov = jac @ cov @ jac.mT + dt[:, None, None] * noise
        h = torch.stack((self.ocv_slope * zn * (1 - zn), one, zero), -1)
        rho = (h[:, None] @ pred_cov @ h[:, :, None]).flatten() + self.voltage_sd**2
        return prior, pred_cov, self.voltage(prior, current, temp), rho


def features(window, span=7, min_span_v=0.001):
    """Causal charge integration and uniform local regression of q on V."""
    if window.ndim != 3 or window.size(-1) != 4 or not window.size(1) or span < 3:
        raise ValueError("Expected [batch, time, 4] and span >= 3")
    t, v, i, temp = window.unbind(-1)
    dt = t.diff(prepend=t[:, :1])
    if not window.isfinite().all() or (dt[:, 1:] <= 0).any():
        raise ValueError("Use finite samples with strictly increasing times")
    dq = i * dt / 3600  # right-end current held over each interval
    q = dq.cumsum(1)
    slopes, flags = [], []
    for k in range(t.size(1)):
        sl = slice(max(0, k + 1 - span), k + 1)
        volts, amps, charge = v[:, sl], i[:, sl], q[:, sl]
        dv = volts - volts.mean(1, keepdim=True)
        valid = (volts.amax(1) - volts.amin(1) >= min_span_v) & (k >= 2)
        valid = valid & ((amps.amin(1) > 0) | (amps.amax(1) < 0))
        slope = (dv * (charge - charge.mean(1, keepdim=True))).sum(1)
        slope = slope / dv.square().sum(1).clamp_min(1e-12)
        slopes.append(torch.where(valid, slope, 0.0))
        flags.append(valid)
    e = torch.stack(
        (
            v,
            q,
            torch.stack(slopes, 1),
            i,
            temp,
            dt,
            v.cummin(1).values,
            v.cummax(1).values,
            t - t[:, :1],
            torch.stack(flags, 1).to(v.dtype),
        ),
        -1,
    )
    return e, dq


class SelectiveStep(nn.Module):
    """One causal Mamba step with exact diagonal zero-order hold."""

    def __init__(self, width, size):
        super().__init__()
        self.inner, self.size = 2 * width, size
        self.norm = nn.RMSNorm(width)
        self.project = nn.Linear(width, 2 * self.inner)
        self.conv = nn.Conv1d(self.inner, self.inner, 4, groups=self.inner)
        self.select = nn.Linear(self.inner, self.inner + 2 * size)
        self.log_rate = nn.Parameter(
            torch.arange(1, size + 1).float().log().repeat(self.inner, 1)
        )
        self.skip = nn.Parameter(torch.ones(self.inner))
        self.out = nn.Linear(self.inner, width)

    def forward(self, y, cache):
        history, memory = cache
        signal, gate = self.project(self.norm(y)).chunk(2, -1)
        buf = torch.cat((history, signal.unsqueeze(-1)), -1)
        v = F.silu((buf * self.conv.weight[:, 0]).sum(-1) + self.conv.bias)
        step, b, c = self.select(v).split((self.inner, self.size, self.size), -1)
        rate = self.log_rate.exp()
        exponent = -F.softplus(step).unsqueeze(-1) * rate
        drive = -torch.expm1(exponent) / rate
        memory = exponent.exp() * memory + drive * b[:, None] * v[..., None]
        result = (memory * c[:, None]).sum(-1) + self.skip * v
        return y + self.out(result * F.silu(gate)), (buf[..., 1:], memory)


class MBMamba(nn.Module):
    def __init__(self, ecm=ECM(), width=64, state_size=16):
        super().__init__()
        self.ecm = ecm
        self.register_buffer("center", torch.zeros(10))
        self.register_buffer("scale", torch.ones(10))
        self.register_buffer("tri", torch.tril_indices(3, 3))
        self.embed = nn.Linear(20, width)
        self.encoder = SelectiveStep(width, state_size)
        self.head = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 9)
        )
        nn.init.normal_(self.head[-1].weight, std=1e-4)
        with torch.no_grad():
            self.head[-1].bias.zero_()
            self.head[-1].bias[[3, 5, 8]] = math.log(math.expm1(1 - 1e-6))

    @torch.no_grad()
    def fit_scaler(self, train_windows):
        e, _ = features(train_windows)
        self.center.copy_(e.mean((0, 1)))
        sd = e.std((0, 1), correction=0)
        self.scale.copy_(torch.where(sd > 1e-6, sd, 1.0))
        return self

    def forward(self, window, target=None, samples=4, confidence=0.95):
        """Return fractional SOH, capacity, interval and final Gaussian state.

        Pass one positive SOH per labeled window or NaN for unlabeled windows.
        Omit target for deterministic inference. Training loss sums over steps
        and windows, with Monte Carlo voltage and analytic health expectations.
        """
        if samples < 1 or not 0 < confidence < 1:
            raise ValueError("Invalid sample count or confidence")
        e, dq = features(window)
        batch = len(window)
        if target is not None:
            if target.shape != (batch,) or ((target <= 0) | target.isinf()).any():
                raise ValueError("Expected one positive SOH or NaN per window")
        cfg, enc = self.ecm, self.encoder
        mean = window.new_tensor(cfg.initial_mean).expand(batch, 3)
        cov = window.new_tensor(cfg.initial_sd).square().diag().expand(batch, 3, 3)
        cache = (
            window.new_zeros(batch, enc.inner, 3),
            window.new_zeros(batch, enc.inner, enc.size),
        )
        loss = window.new_zeros(())
        row, col = self.tri
        for k in range(window.size(1)):
            _, v, i, temp = window[:, k].unbind(-1)
            prior, pred_cov, vhat, rho = cfg.predict(
                mean, cov, dq[:, k], e[:, k, 5], i, temp
            )
            innovation = (v - vhat) / rho.sqrt()
            inputs = torch.cat(
                (
                    (e[:, k] - self.center) / self.scale,
                    innovation[:, None],
                    prior,
                    pred_cov[:, row, col],
                ),
                -1,
            )
            output, cache = enc(self.embed(inputs), cache)
            delta, gamma = self.head(output).split((3, 6), -1)
            g = window.new_zeros(batch, 3, 3)
            g[:, row, col] = torch.where(row == col, F.softplus(gamma) + 1e-6, gamma)
            lower = torch.linalg.cholesky((pred_cov + pred_cov.mT) * 0.5)
            mean = prior + (lower @ delta.unsqueeze(-1)).squeeze(-1)
            factor = lower @ g
            cov = factor @ factor.mT
            if target is not None:
                eps = window.new_empty(samples, batch, 3, 1).normal_()
                states = mean + (factor @ eps).squeeze(-1)
                residual = cfg.voltage(states, i, temp) - v
                nll = 0.5 * (residual / cfg.voltage_sd).square().mean(0)
                logdet = g.diagonal(dim1=-2, dim2=-1).log().sum(-1)
                kl = (
                    0.5 * (delta.square().sum(-1) + g.square().sum((1, 2)) - 3) - logdet
                )
                loss = (
                    loss
                    + (
                        nll + math.log(cfg.voltage_sd * math.sqrt(2 * math.pi)) + kl
                    ).sum()
                )

        a, var = mean[:, 2], cov[:, 2, 2]
        soh = torch.exp(a + 0.5 * var)
        radius = math.sqrt(2) * torch.erfinv(window.new_tensor(confidence)) * var.sqrt()
        result = dict(
            soh=soh,
            capacity_ah=cfg.capacity_ah * soh,
            mean=mean,
            covariance=cov,
            interval=torch.stack((a - radius, a + radius), -1).exp(),
        )
        if target is not None:
            valid = target.isfinite()
            mse = (soh[valid] - target[valid]).square() + soh[valid].square() * var[
                valid
            ].expm1()
            result["loss"] = (
                loss
                + (
                    0.5 * mse / cfg.soh_sd**2
                    + math.log(cfg.soh_sd * math.sqrt(2 * math.pi))
                ).sum()
            )
        return result


if __name__ == "__main__":
    torch.manual_seed(13)
    time = torch.arange(0.0, 301.0, 10.0)
    data = torch.stack(
        (time, 3.7 - 0.0004 * time, -torch.ones_like(time), 24 + 0.002 * time), -1
    ).unsqueeze(0)
    model = MBMamba().fit_scaler(data)
    result = model(data, torch.tensor([0.9]))
    result["loss"].backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )
    print("Synthetic forward and backward checks passed.")
