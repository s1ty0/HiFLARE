"""Existing GroundedFlare interface plus an isolated auxiliary decoder."""
from argparse import Namespace

import torch
from torch import nn

from .common import VENDOR
from .reconstruction import Decoder


class PastEventEncoder(nn.Module):
    """Encode causal onset times/amplitudes; padding never becomes an event token."""
    def __init__(self, width=128, layers=2, heads=4):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.LayerNorm(width))
        self.rank = nn.Parameter(torch.zeros(1, 64, width))
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.normal_(self.rank, std=0.02)
        nn.init.normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(width, heads, width*4, 0.1,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(width)

    def forward(self, dt, amp, valid):
        valid = valid.bool()
        safe_dt = torch.where(valid, dt, torch.zeros_like(dt))
        safe_amp = torch.where(valid, amp, torch.zeros_like(amp))
        features = torch.stack([torch.log1p(safe_dt), torch.asinh(safe_amp), valid.float()], dim=-1)
        tokens = self.input(features)+self.rank
        cls = self.cls.expand(len(tokens), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        padding = torch.cat([torch.zeros((len(valid), 1), dtype=torch.bool, device=valid.device),
                             ~valid], dim=1)
        return self.norm(self.encoder(tokens, src_key_padding_mask=padding)[:, 0])


class HistoricalEventDetector(nn.Module):
    """Predict past flare-active cadences from observed light-curve channels."""
    def __init__(self, width=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(4, width, 9, padding=4), nn.GELU(),
            nn.Conv1d(width, width, 9, padding=4), nn.GELU(),
            nn.Conv1d(width, width, 5, padding=2), nn.GELU())
        self.logit = nn.Conv1d(width, 1, 1)
        self.norm = nn.LayerNorm(width)

    def forward(self, x4):
        features = self.net(x4)
        logits = self.logit(features)[:, 0]
        observed = x4[:, 2] < 0.5
        weights = torch.sigmoid(logits)*observed.float()
        pooled = (features*weights[:, None]).sum(dim=-1)/weights.sum(dim=-1, keepdim=True).clamp(min=1e-4)
        return logits, self.norm(pooled)


class HistoryCore(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.register_buffer("mean", torch.zeros(8))
        self.register_buffer("std", torch.ones(8))
        self.enc = nn.Sequential(nn.Linear(8, width), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(width, width), nn.GELU())
        self.head48, self.head480 = nn.Linear(width, 2), nn.Linear(width, 2)
        self.d = width

    def encode(self, x4, hist, act):
        return self.enc((torch.cat([hist, act], dim=-1)-self.mean)/self.std)


class SmallCore(nn.Module):
    """Optional cheap pilot; not the old 1024-wide numerical encoder."""
    def __init__(self, width=128):
        super().__init__()
        self.d = width
        self.patch = nn.Conv1d(4, width, 16, stride=8)
        self.pos = nn.Parameter(torch.zeros(1, 63, width))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(width, 4, width*4, 0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2)
        self.history = nn.Sequential(nn.Linear(5, 64), nn.ReLU(), nn.Linear(64, width))
        self.rate = nn.Linear(3, width)
        nn.init.zeros_(self.rate.weight)
        nn.init.zeros_(self.rate.bias)
        self.head48, self.head480 = nn.Linear(width, 2), nn.Linear(width, 2)

    def encode(self, x4, hist, act):
        tokens = self.patch(x4).transpose(1, 2)+self.pos
        z = self.encoder(tokens).mean(dim=1)
        return z+self.history(hist)+self.rate(act)


class ExperimentModel(nn.Module):
    def __init__(self, cfg, plm_path=None):
        super().__init__()
        self.arch, self.aux = cfg["arch"], cfg["aux"]
        self.event_sequence = bool(cfg["event_sequence"])
        self.event_mask_aux = bool(cfg["event_mask_aux"])
        self._latent = None
        if self.arch == "history":
            if self.aux != "none":
                raise ValueError("History-only has no photometric decoder")
            self.core = HistoryCore()
            d = self.core.d
        elif self.arch == "small":
            self.core = SmallCore()
            d = self.core.d
        elif self.arch == "legacy":
            if plm_path is None:
                raise ValueError("legacy needs a local backbone directory")
            from gf_model import GroundedFlare
            peft = cfg.get("peft", "lora")
            c = Namespace(encoder_type=cfg.get("encoder_type", "llm"),
                          encoder_layers=int(cfg.get("encoder_layers", 2)),
                          d_model=768, patch=16, stride=8,
                          plm_path=str(plm_path), pool="cls", use_maskaware=True,
                          use_history=bool(cfg.get("use_history", True)), use_meta=False,
                          use_rate=bool(cfg.get("use_rate", True)), rate_scale=1.,
                          hist_token=bool(cfg.get("hist_token", True)),
                          hist_film=bool(cfg.get("hist_film", True)),
                          film_rise=bool(cfg.get("film_rise", True)),
                          use_pp=False, use_p1=False, use_p2=False, use_film=bool(cfg["film"]),
                          flare_fuse="none", flare_dim_ff=0, decomp="none", diff_ch=False,
                          label_smooth=0., random_init=bool(cfg.get("random_init", False)),
                          peft=peft, lora_r=8, lora_alpha=16)
            self.core = GroundedFlare(c)
            actual_d = self.core.backbone.config.hidden_size
            if actual_d != 768:
                raise ValueError("Backbone hidden size must be 768 for this screen")
            if peft == "lora":
                from gf_modules import LoRALinear
                if not any(isinstance(m, LoRALinear) for m in self.core.backbone.modules()):
                    raise RuntimeError("LoRA matched no modules; use peft=none for this backbone")
            # Existing rise head is inactive and never used as training supervision here.
            for p in self.core.head_rise.parameters():
                p.requires_grad_(False)
            self.core.head48.register_forward_pre_hook(self._capture)
            d = 768
        else:
            raise ValueError("Unknown architecture")
        self.decoder = None
        if self.aux != "none":
            # Do not shift the main model/dropout RNG when adding a decoder.
            with torch.random.fork_rng(devices=[]):
                generator = torch.Generator(device="cpu").manual_seed(int(cfg["seed"])+3107)
                torch.set_rng_state(generator.get_state())
                self.decoder = Decoder(d, self.aux, cfg["decoder_hidden"], cfg["cadence_min"], cfg["exposure_min"])
        width = int(cfg["event_width"])
        self.event_encoder = (PastEventEncoder(width, int(cfg["event_layers"]),
                                               int(cfg["event_heads"]))
                              if self.event_sequence else None)
        self.event_detector = HistoricalEventDetector(width) if self.event_mask_aux else None
        branches = int(self.event_sequence)+int(self.event_mask_aux)
        self.event_fusion = None
        self.event_gate = None
        if branches:
            self.event_fusion = nn.Sequential(nn.LayerNorm(d+branches*width),
                                              nn.Linear(d+branches*width, d), nn.GELU(),
                                              nn.Dropout(0.1), nn.Linear(d, d))
            self.event_gate = nn.Parameter(torch.tensor(-2.1972246))  # sigmoid = 0.1

    def _capture(self, module, args):
        self._latent = args[0]

    def forward(self, x4, hist, act, past_dt=None, past_amp=None, past_valid=None):
        # There is deliberately no argument for future labels/counts/rise.
        if self.arch == "legacy":
            self._latent = None
            l48, l480, _, _ = self.core(x4, hist, meta=None, pp=None, wl=None, act=act)
            z = self._latent
            if z is None:
                raise RuntimeError("Legacy representation hook failed")
        else:
            z = self.core.encode(x4, hist, act)
            l48, l480 = self.core.head48(z), self.core.head480(z)
        parts = {}
        event_parts = []
        if self.event_sequence:
            if past_dt is None or past_amp is None or past_valid is None:
                raise ValueError("Event-sequence model requires causal past-event tensors")
            z_event = self.event_encoder(past_dt, past_amp, past_valid)
            event_parts.append(z_event)
            parts["event_sequence"] = z_event
        if self.event_mask_aux:
            event_logits, z_detect = self.event_detector(x4)
            event_parts.append(z_detect)
            parts["event_logits"] = event_logits
            parts["event_detect"] = z_detect
        if event_parts:
            delta = self.event_fusion(torch.cat([z]+event_parts, dim=-1))
            parts["event_gate"] = torch.sigmoid(self.event_gate)
            z = z+parts["event_gate"]*delta
            l48, l480 = self.core.head48(z), self.core.head480(z)
        recon, reconstruction_parts = self.decoder(z) if self.decoder is not None else (None, {})
        parts.update(reconstruction_parts)
        return l48, l480, recon, parts

    def feature_state(self):
        return {k: v.detach().cpu() for k, v in self.core.state_dict().items()
                if not k.startswith(("head48.", "head480.", "head_rise."))}

    def load_feature_state(self, state):
        current = self.core.state_dict()
        wanted = set(self.feature_state())
        if set(state) != wanted:
            raise ValueError("Pretraining feature keys do not match this architecture")
        current.update(state)
        self.core.load_state_dict(current, strict=True)
