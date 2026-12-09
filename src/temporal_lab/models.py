"""Shared patch encoder, reconstruction head and probabilistic forecast heads."""
import torch
from torch import nn
from torch.nn import functional as F
from .config import Config

QUANTILES = (0.1, 0.5, 0.9)


def make_mask(n: int, patches: int, ratio: float, generator: torch.Generator):
    count = min(patches - 1, max(1, round(patches * ratio)))
    ranks = torch.rand((n, patches), generator=generator).argsort(dim=1)
    return torch.zeros((n, patches), dtype=torch.bool).scatter_(1, ranks[:, :count], True)


def context_scale(x: torch.Tensor, visible: torch.Tensor | None = None):
    """Statistics from visible inputs only; never from masked points or labels."""
    if visible is None:
        visible = torch.ones_like(x, dtype=torch.bool)
    weights = visible.to(x.dtype)
    n = weights.sum(-1, keepdim=True).clamp_min(1)
    mu = (torch.where(visible, x, 0.) * weights).sum(-1, keepdim=True) / n
    centered = x - mu
    var = torch.where(visible, centered.square(), 0.).sum(-1, keepdim=True) / n
    scale = var.sqrt().clamp_min(1e-6)
    return centered / scale, mu, scale


class PatchEncoder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.patch = cfg.patch
        self.n_patches = cfg.context // cfg.patch
        self.embed = nn.Linear(cfg.patch, cfg.width)
        self.position = nn.Parameter(torch.empty(1, self.n_patches, cfg.width))
        self.mask_token = nn.Parameter(torch.empty(1, 1, cfg.width))
        nn.init.normal_(self.position, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        layer = nn.TransformerEncoderLayer(cfg.width, cfg.heads, dim_feedforward=2 * cfg.width,
                                           dropout=cfg.dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.layers = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.width)

    def forward(self, normalized, mask=None):
        patches = normalized.reshape(-1, self.n_patches, self.patch)
        if mask is not None:
            # Even the patch projection does not receive hidden input values.
            patches = patches.masked_fill(mask[..., None], 0.)
        z = self.embed(patches)
        if mask is not None:
            z = torch.where(mask[..., None], self.mask_token.expand_as(z), z)
        return self.norm(self.layers(z + self.position))


class MaskedModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.encoder = PatchEncoder(cfg)
        self.reconstruct = nn.Linear(cfg.width, cfg.patch)
        self.patch = cfg.patch

    def forward(self, x, mask):
        visible = ~mask.repeat_interleave(self.patch, dim=1)
        xn, mu, scale = context_scale(x, visible)
        prediction = self.reconstruct(self.encoder(xn, mask)).reshape_as(xn)
        return prediction, xn, mu, scale

    def loss(self, x, mask):
        pred, truth, _, _ = self(x, mask)
        hidden = mask.repeat_interleave(self.patch, dim=1)
        return (pred[hidden] - truth[hidden]).square().mean()


def ordered_quantiles(raw):
    """A median and two positive widths enforce non-crossing quantiles."""
    median = raw[..., 0]
    return torch.stack([median - F.softplus(raw[..., 1]), median,
                        median + F.softplus(raw[..., 2])], dim=-1)


class PatchForecaster(nn.Module):
    def __init__(self, cfg, encoder_state=None, freeze=False):
        super().__init__()
        self.cfg = cfg
        self.encoder = PatchEncoder(cfg)
        if encoder_state is not None:
            self.encoder.load_state_dict(encoder_state, strict=True)
        self.freeze = freeze
        if freeze:
            self.encoder.requires_grad_(False)
            self.encoder.eval()
        self.head = nn.Linear(self.encoder.n_patches * cfg.width, cfg.horizon * 3)

    def train(self, mode=True):
        super().train(mode)
        # A frozen representation must also disable encoder dropout.
        if self.freeze:
            self.encoder.eval()
        return self

    def forward(self, x):
        xn, mu, sd = context_scale(x)
        if self.freeze:
            with torch.no_grad():
                z = self.encoder(xn)
        else:
            z = self.encoder(xn)
        raw = self.head(z.flatten(1)).reshape(-1, self.cfg.horizon, 3)
        start = self.cfg.context - self.cfg.season
        baseline = xn[:, start:start+self.cfg.horizon]
        q = ordered_quantiles(raw) + baseline[..., None]
        return q, mu, sd


class LSTMForecaster(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # LSTM receives the same sequence of patches, not a shorter history.
        self.lstm = nn.LSTM(cfg.patch, cfg.width, num_layers=cfg.layers,
                            batch_first=True, dropout=cfg.dropout if cfg.layers > 1 else 0.)
        self.head = nn.Linear(cfg.width, cfg.horizon * 3)

    def forward(self, x):
        xn, mu, sd = context_scale(x)
        z, _ = self.lstm(xn.reshape(len(x), -1, self.cfg.patch))
        raw = self.head(z[:, -1]).reshape(-1, self.cfg.horizon, 3)
        start = self.cfg.context - self.cfg.season
        baseline = xn[:, start:start+self.cfg.horizon]
        return ordered_quantiles(raw) + baseline[..., None], mu, sd


def pinball(q: torch.Tensor, target: torch.Tensor):
    tau = torch.tensor(QUANTILES, dtype=q.dtype, device=q.device)
    error = target[..., None] - q
    return torch.maximum(tau * error, (tau - 1.) * error).mean()


def forecast_loss(model, x, y):
    q, mu, sd = model(x)
    return pinball(q, (y - mu) / sd)


@torch.no_grad()
def predict(model, x):
    q, mu, sd = model(x)
    return q * sd[..., None] + mu[..., None]
