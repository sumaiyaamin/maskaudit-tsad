"""H2 models (PyTorch): LSTM-AE and SCCA-AD, following PROTOCOL_H2.md.

Conventions: tensors are (B, L, D); mask m = 1 observed, 0 missing.

Window-local features (documented per the group's review):
* tsl (time since last seen): computed INSIDE each window. Boundary initialisation: the window starts with no history, so a
  channel unobserved at steps 0..t has tsl = (t + 1) / L (as if last seen at step -1). A channel with NO observation in the
  whole window therefore has tsl = (t + 1) / L at every step t, rising to 1.0 at the last step. Observed entries have tsl = 0.
  Scaling: tsl is divided by the window length L (100 in the protocol), so tsl is in [0, 1].
* Value fill, two levels: (i) the pipeline forward-fills the whole SERIES causally before windowing (training-mean start), so
  a window's first steps may carry values from before the window; (ii) entries hidden artificially during SCCA-AD training
  are refilled IN-WINDOW with the last still-visible value of that window, or 0 (= training mean in standardised units) if the
  channel has no visible value earlier in the window. So at a window boundary the two fills can differ for the same entry.
  The model itself never fills: it receives x as given.
* Causality: SCCA-AD output at step t depends only on x, m at steps <= t (causal CNN, per-step cross-channel attention,
  cumulative-share bias). LSTM-AE is a sequence autoencoder (final hidden state summarises the whole window) and is NOT causal;
  it is a window-level reconstruction model by design. Models take
``forward(x, m)`` where ``x`` is the value input already filled by the pipeline (causal forward fill, so values at
missing entries are never used raw) and ``m`` is the TRUE mask of the window. The mask flag is a model attribute:

* ``flag="actual"``: the model sees m and time-since-last-seen (tsl) computed from m.
* ``flag="allobs"``: the model sees m = 1 and tsl = 0 (and, for SCCA-AD, attention bias = lambda*log(1) = 0).
  Same input width and capacity; only the information changes.

The flag affects only what the model SEES. Losses and scoring always use the true mask. No labels appear anywhere here.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

FLAGS = ("actual", "allobs")


def time_since_last_seen_window(m):
    """In-window time since last observation, scaled by L. m (B, L, D) -> (B, L, D) in [0, (L)/L].
    Observed entries -> 0. Entries with no earlier observation in the window -> (t + 1) / L."""
    B, L, D = m.shape
    t = torch.arange(L, device=m.device, dtype=torch.long).view(1, L, 1).expand(B, L, D)
    last = torch.where(m > 0, t, torch.full_like(t, -1)).cummax(dim=1).values
    return (t - last).to(m.dtype) / float(L)


def causal_refill(x, m):
    """Replace entries with m = 0 by the last observed value earlier in the same window (0 if none; 0 = training mean
    in standardised units). Used for training-time extra hiding. Entries with m = 1 are untouched."""
    B, L, D = m.shape
    t = torch.arange(L, device=m.device, dtype=torch.long).view(1, L, 1).expand(B, L, D)
    last = torch.where(m > 0, t, torch.full_like(t, -1)).cummax(dim=1).values
    gathered = torch.gather(x, 1, last.clamp(min=0))
    return torch.where(last >= 0, gathered, torch.zeros_like(x))


def masked_recon_loss(recon, target, weight, eps=1e-8):
    """Weighted mean squared error: sum(w * (r - t)^2) / (sum(w) + eps). A window with sum(w) = 0 gives exactly 0
    (and a finite, zero gradient) instead of NaN."""
    se = (recon - target) ** 2
    return (weight * se).sum() / (weight.sum() + eps)


def _check_flag(flag):
    if flag not in FLAGS:
        raise ValueError(f"flag must be one of {FLAGS}, got {flag!r}")


class LSTMAE(nn.Module):
    """LSTM autoencoder. Input per time step = [filled value, mask, tsl] (3D wide). The encoder's final hidden state is
    a bottleneck; the decoder unrolls from it and reconstructs all D channels at every time step."""

    def __init__(self, n_features, hidden=64, latent=32, flag="actual", num_layers=1):
        super().__init__()
        _check_flag(flag)
        self.n_features, self.flag = n_features, flag
        self.encoder = nn.LSTM(3 * n_features, hidden, num_layers=num_layers, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.decoder = nn.LSTM(hidden, hidden, num_layers=num_layers, batch_first=True)
        self.out = nn.Linear(hidden, n_features)

    def model_inputs(self, x, m):
        """(value, mask, tsl) exactly as the network sees them, after applying the flag."""
        if self.flag == "allobs":
            return x, torch.ones_like(m), torch.zeros_like(m)
        return x, m, time_since_last_seen_window(m)

    def forward(self, x, m):
        v, mm, tsl = self.model_inputs(x, m)
        _, (h, _) = self.encoder(torch.cat([v, mm, tsl], dim=-1))
        z = self.to_latent(h[-1])
        d_in = torch.tanh(self.from_latent(z)).unsqueeze(1).expand(-1, x.shape[1], -1)
        dec, _ = self.decoder(d_in)
        return self.out(dec)

    def training_loss(self, x, m, gen=None, context=0):
        """Reconstruct the observed entries (true mask) of the filled input. ``gen`` unused (API parity).
        ``context`` = number of leading steps that are fill-context only (already filled by the caller): the model sees
        and is scored on x[:, context:] only."""
        x, m = x[:, context:], m[:, context:]
        recon = self(x, m)
        return masked_recon_loss(recon, x, m)

    def loss_prepared(self, x_in, m_in, target, weight):
        """Series-level training: inputs were prepared by the data pipeline (causal fill under m_in); the model sees the L-step
        window only. Loss = weighted MSE against the true values, weights from the true training mask."""
        return masked_recon_loss(self(x_in, m_in), target, weight)

    @torch.no_grad()
    def squared_error(self, x, m):
        return (self(x, m) - x) ** 2


class _CausalBlock(nn.Module):
    def __init__(self, ch, dilation, kernel=3):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(ch, ch, kernel, dilation=dilation)

    def forward(self, h):  # (N, ch, L); left padding only -> causal
        return h + F.gelu(self.conv(F.pad(h, (self.pad, 0))))


class SCCAAD(nn.Module):
    """Support-Conditioned Cross-Channel Autoencoder.

    1. Per-channel features [value, mask, tsl] -> shared (channel-agnostic weights) dilated causal 1D-CNN -> h_c.
    2. Channel embedding added to h_c.
    3. Cross-channel attention at each time step over channels, with key-side logit bias
         lambda * log(r[t,k] + eps),
       Revised (causal): observed_share is the CUMULATIVE share r[t,k] = sum(m[:t+1,k]) / (t+1), so the bias at step t uses
       only mask values up to t, is channel-specific (per key channel k) and is exactly 0 under flag allobs.
       Logits are computed in float32; eps > 0 keeps the bias finite (a channel unobserved so far gets lambda*log(eps)).
    3b. Output head per channel (shared weights + channel embedding) from [h_c, attention context_c].
    Training: extra hiding of ``hide_rate`` of the observed entries, with loss weight 1 + gamma*u on the hidden entries
    (u = 1 for hidden, 0 otherwise) and weight 1 on visible observed entries; missing entries have weight 0.
    """

    def __init__(self, n_features, channels=32, heads=4, dilations=(1, 2, 4, 8), flag="actual",
                 bias_lambda=1.0, eps=1e-2, hide_rate=0.2, gamma=1.0, use_bias=True, use_hiding=True):
        super().__init__()
        _check_flag(flag)
        if channels % heads:
            raise ValueError("channels must be divisible by heads")
        self.n_features, self.flag, self.heads = n_features, flag, heads
        self.bias_lambda, self.eps = float(bias_lambda), float(eps)
        self.hide_rate, self.gamma = float(hide_rate), float(gamma)
        self.use_bias, self.use_hiding = use_bias, use_hiding
        self.inp = nn.Conv1d(3, channels, 1)
        self.blocks = nn.ModuleList([_CausalBlock(channels, d) for d in dilations])
        self.chan_emb = nn.Parameter(torch.randn(n_features, channels) * 0.1)
        self.q = nn.Linear(channels, channels)
        self.k = nn.Linear(channels, channels, bias=False)  # a key bias is softmax-invariant (zero gradient)
        self.v = nn.Linear(channels, channels)
        self.attn_out = nn.Linear(channels, channels)
        self.head = nn.Sequential(nn.Linear(2 * channels, channels), nn.GELU(), nn.Linear(channels, 1))

    def model_inputs(self, x, m):
        if self.flag == "allobs":
            return x, torch.ones_like(m), torch.zeros_like(m)
        return x, m, time_since_last_seen_window(m)

    def attention_bias(self, mm):
        """(B, L, D) key-side bias: lambda * log(r[t,d] + eps), r[t,d] = cumulative observed share of channel d up to and
        including step t (uses no future mask values). Exactly 0 under flag allobs or use_bias=False."""
        B, L, D = mm.shape
        if not self.use_bias or self.flag == "allobs":
            return torch.zeros(B, L, D, device=mm.device, dtype=torch.float32)
        steps = torch.arange(1, L + 1, device=mm.device, dtype=torch.float32).view(1, L, 1)
        r = mm.float().cumsum(dim=1) / steps
        return self.bias_lambda * torch.log(r + self.eps)

    def forward(self, x, m):
        B, L, D = x.shape
        v, mm, tsl = self.model_inputs(x, m)
        feats = torch.stack([v, mm, tsl], dim=-1)                       # (B, L, D, 3)
        h = feats.permute(0, 2, 3, 1).reshape(B * D, 3, L)               # channels folded into the batch
        h = self.inp(h)
        for blk in self.blocks:
            h = blk(h)
        h = h.reshape(B, D, -1, L).permute(0, 3, 1, 2)                   # (B, L, D, C)
        h = h + self.chan_emb.view(1, 1, D, -1)
        C, H = h.shape[-1], self.heads
        dh = C // H
        q = self.q(h).view(B, L, D, H, dh).float()
        k = self.k(h).view(B, L, D, H, dh).float()
        val = self.v(h).view(B, L, D, H, dh)
        logits = torch.einsum("bldhe,blkhe->bldkh", q, k) / math.sqrt(dh)  # (B, L, D_query, D_key, H)
        bias = self.attention_bias(mm)                                    # (B, L, D_key)
        logits = logits + bias.view(B, L, 1, D, 1)
        att = torch.softmax(logits, dim=3).to(val.dtype)
        ctx = torch.einsum("bldkh,blkhe->bldhe", att, val).reshape(B, L, D, C)
        ctx = self.attn_out(ctx)
        out = self.head(torch.cat([h, ctx], dim=-1)).squeeze(-1)         # (B, L, D)
        return out

    def hide_extra(self, x, m, gen=None, protect=0):
        """Training-time extra hiding of ``hide_rate`` of the observed entries. Returns (x_in, m_in, u) with u = 1 on
        newly hidden entries. Hidden values are replaced by the in-window causal last observation (0 if none)."""
        if not self.use_hiding or self.hide_rate <= 0:
            return x, m, torch.zeros_like(m)
        r = torch.rand(m.shape, device=m.device, generator=gen)
        u = ((r < self.hide_rate) & (m > 0)).to(m.dtype)
        if protect:
            u = torch.cat([torch.zeros_like(u[:, :protect]), u[:, protect:]], dim=1)   # context steps are never hidden
        m_in = m * (1.0 - u)
        return causal_refill(x, m_in), m_in, u

    def training_loss(self, x, m, gen=None, context=0):
        """x, m: (B, context + L, D). The first ``context`` steps only provide fill history (never hidden, never scored);
        extra hiding and refill act on the whole segment, and the model sees/scores the last L steps."""
        x_in, m_in, u = self.hide_extra(x, m, gen, protect=context)
        recon = self(x_in[:, context:], m_in[:, context:])
        w = (m * (1.0 + self.gamma * u))[:, context:]   # observed entries; hidden-observed entries upweighted
        return masked_recon_loss(recon, x[:, context:], w)

    def loss_prepared(self, x_in, m_in, target, weight):
        return masked_recon_loss(self(x_in, m_in), target, weight)

    @torch.no_grad()
    def squared_error(self, x, m):
        return (self(x, m) - x) ** 2


def make_model(name, n_features, flag="actual", **kw):
    if name == "lstm_ae":
        return LSTMAE(n_features, flag=flag, **kw)
    if name == "scca_ad":
        return SCCAAD(n_features, flag=flag, **kw)
    raise ValueError(name)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
