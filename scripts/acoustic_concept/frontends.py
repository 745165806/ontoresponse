"""Physical-time observations and the real, differentiable two-block SSL suffix."""
from unittest.mock import patch

import numpy as np
import torch
from scipy.fft import dct
from torch import nn
from torch.nn import functional as F

from ontoresponse.experts.base import FrozenExpert

SAMPLES, WIN, HOP, FFT = 64600, 400, 160, 512


def delta(values, valid):
    diff = torch.zeros_like(values)
    mask = torch.zeros_like(valid)
    mask[:, 2:-2] = valid.unfold(1, 5, 1).all(-1)
    diff[:, 2:-2] = ((values[:, 3:-1] - values[:, 1:-3]) +
                      2 * (values[:, 4:] - values[:, :-4])) / 10
    return diff * mask.unsqueeze(-1), mask


class Acoustic(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("win", torch.hann_window(WIN, periodic=True))
        bins = torch.arange(FFT // 2 + 1) * (16000 / FFT)
        edges = torch.linspace(0, 8000, 72)
        rise = (bins[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
        fall = (edges[2:] - bins[:, None]) / (edges[2:] - edges[1:-1])
        self.register_buffer("filters", torch.minimum(rise, fall).clamp_min(0))
        self.register_buffer("basis", torch.tensor(dct(np.eye(70), type=2, norm="ortho", axis=1)[:, :20], dtype=torch.float32))
        self.register_buffer("starts", torch.arange(0, SAMPLES-WIN+1, HOP))

    def forward(self, wave, lengths):
        # Samples beyond lengths may contain the SSL repeat. No accepted window touches them.
        with torch.autocast(wave.device.type, enabled=False):
            x = wave.float()
            valid = self.starts[None] + WIN <= lengths[:, None]
            def spectrum(signal):
                return torch.fft.rfft(signal.unfold(1, WIN, HOP) * self.win, n=FFT)
            pre = torch.cat((x[:, :1], x[:, 1:] - 0.97*x[:, :-1]), 1)
            lfcc = (spectrum(pre).abs().square() @ self.filters).clamp_min(1e-10).log() @ self.basis
            lfcc = lfcc * valid.unsqueeze(-1)
            velocity, vm = delta(lfcc, valid)
            acceleration, dm = delta(velocity, vm)
            dynamics = torch.cat((velocity, acceleration), -1) * dm.unsqueeze(-1)
            signal = spectrum(x)
            full_power = signal.abs().square() * valid.unsqueeze(-1)
            peak = full_power.amax((1, 2), keepdim=True)
            power = full_power[:, :, 1:-1]
            threshold = (1e-6 * peak).clamp_min(1e-12)
            use = (power >= threshold) & valid[:, :, None]
            signal = signal[:, :, 1:-1]
            pair = use[:, 1:] & use[:, :-1]
            phase = (signal[:, 1:] * signal[:, :-1].conj()) / (signal[:, 1:].abs() * signal[:, :-1].abs()).clamp_min(1e-12)
            phase = torch.where(pair, phase, 0)
            phase = F.pad(torch.cat((phase.real, phase.imag, pair.float()), -1), (0, 0, 1, 0))
            pm = F.pad(pair.any(-1), (1, 0))
            return (lfcc, dynamics, phase), (valid, dm, pm)


class SpeechFrames:
    """Use the upstream forward for original scores; reuse its exact frozen prefix for FT."""
    def __init__(self, spec, crop, device):
        self.expert = FrozenExpert(spec, crop, device)
        self.model = self.expert.model
        self.ssl = self.model.ssl_model.model
        self.encoder = self.ssl.encoder
        self.last = self.encoder.layers[-2:]
        self.spoof, self.real = spec["spoof_index"], spec["bonafide_index"]
        field, stride = 1, 1
        self.geometry = []
        for stage in self.ssl.feature_extractor.conv_layers:
            conv, = [m for m in stage if isinstance(m, nn.Conv1d)]
            if conv.padding != (0,) or conv.dilation != (1,):
                raise ValueError("Unsupported convolutional time geometry")
            kernel, step = conv.kernel_size[0], conv.stride[0]
            self.geometry.append([kernel, step])
            field += (kernel-1)*stride
            stride *= step
        self.field, self.stride = field, stride
        physical_frames = 1 + (SAMPLES-field)//stride
        self.n_frames = physical_frames - physical_frames % self.ssl.crop_seq_to_multiple
        self.dimension = self.model.LL.in_features
        self.starts = torch.arange(self.n_frames, device=device)*stride

    def set_adapt(self, enabled):
        self.model.eval().requires_grad_(False)
        self.last.requires_grad_(enabled)

    def valid(self, lengths):
        return self.starts[None] + self.field <= lengths[:, None]

    def original(self, wave):
        captured = {}
        def grab_prefix(module, args):
            captured["prefix"] = args[0].transpose(0, 1)
        def grab_frames(module, args):
            captured["frames"] = args[0]
        with self.last[0].register_forward_pre_hook(grab_prefix), self.model.LL.register_forward_pre_hook(grab_frames):
            logits = self.model(wave)
        h = captured["frames"]
        if h.shape[1:] != (self.n_frames, self.dimension):
            raise ValueError("SSL time/feature axes disagree with real checkpoint")
        return h, logits[:, self.spoof] - logits[:, self.real], captured["prefix"]

    def suffix(self, prefix):
        # Input is captured after position convolution, before the penultimate block,
        # including fairseq's own attention padding, not the waveform repeat mask.
        x = prefix.transpose(0, 1)
        pad = None
        if x.shape[0] > self.n_frames:
            pad = torch.arange(x.shape[0],device=x.device)[None].expand(x.shape[1],-1) >= self.n_frames
        for layer in self.last:
            x, _ = layer(x, self_attn_padding_mask=pad, need_weights=False)
        h = x[:self.n_frames].transpose(0, 1)
        if self.encoder.layer_norm_first:
            h = self.encoder.layer_norm(h)
        # The unmodified upstream AASIST graph consumes h and propagates its gradient.
        with patch.object(self.model.ssl_model, "extract_feat", return_value=h):
            logits = self.model(h)
        return h, logits[:, self.spoof] - logits[:, self.real]
