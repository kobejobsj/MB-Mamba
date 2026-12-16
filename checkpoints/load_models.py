"""Example discharge models. Run python -m checkpoints.load_models from the repository root."""
import math
import torch
from torch import nn
from scripts.mamba import MambaBlock
from pathlib import Path


class Ours(nn.Module):
    def __init__(self, config, scaler, seed):
        super().__init__()
        self.config = config
        width = config["width"]
        for name in ("lower", "upper", "mean", "std"):
            self.register_buffer(name, torch.tensor(scaler[name], dtype=torch.float32))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 17011)
            self.embedding = nn.Linear(12, width)
            _ = nn.Linear(4, width, bias=False)
            self.norm = nn.RMSNorm(width, eps=1e-05)
            self.head = nn.Sequential(
                nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1)
            )
            nn.init.normal_(self.head[-1].weight, std=0.001)
            nn.init.constant_(self.head[-1].bias, config["initial_mean"])
        self.encoder = MambaBlock(width, config["state_size"], 2, 4)
        self.extra_blocks = nn.ModuleList()
        if config["state_aux_weight"] > 0:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 45011)
                self.state_norm = nn.RMSNorm(width, eps=1e-05)
                self.state_head = nn.Linear(width, 1)
                nn.init.normal_(self.state_head.weight, std=0.001)
                nn.init.constant_(self.state_head.bias, config["initial_mean"])

    def scale(self, x):
        x = (
            torch.maximum(torch.minimum(x, self.upper), self.lower) - self.mean
        ) / self.std
        if self.config["feature_guard"]:
            keep = x.new_ones(12)
            keep[[1, 3, 5, 8]] = 0
            x = x * keep
        return x

    def pool(self, states, mask):
        lengths = mask.sum(1)
        last = states[torch.arange(len(states), device=states.device), lengths - 1]
        average = (states * mask[:, :, None]).sum(1) / lengths[:, None]
        return 0.5 * (last + average)

    def forward(self, x, mask):
        embedded = self.embedding(self.scale(x))
        state_component = None
        if self.training and self.config["state_aux_weight"] > 0:
            states, state_component = self.encoder(embedded, True)
        else:
            states = self.encoder(embedded)
        result = {"soh": self.head(self.norm(self.pool(states, mask))).squeeze(-1)}
        if state_component is not None:
            result["state_soh"] = self.state_head(
                self.state_norm(self.pool(state_component, mask))
            ).squeeze(-1)
        return result

def load_model(dataset):
    path = Path(__file__).with_name(f"{dataset}_b01_s013.pt")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = Ours(ckpt["model"], ckpt["normalization"], ckpt["seed"])
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.eval()


if __name__ == "__main__":
    with torch.inference_mode():
        for dataset in ("nasa", "xjtu"):
            model = load_model(dataset)
            x = model.mean.reshape(1, 1, 12).repeat(1, 30, 1)
            mask = torch.ones(x.shape[:2], dtype=torch.bool)
            output = model(x, mask)["soh"]
            assert output.shape == (1,) and torch.isfinite(output).all()
            print(dataset, "CPU forward pass OK")
