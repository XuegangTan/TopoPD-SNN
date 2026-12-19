"""Single-layer spiking residual topology refinement."""

import math
import torch
from torch import nn
from spikingjelly.activation_based import functional, neuron, surrogate

from .mpd_surrogate import MPDLIFNode


class SpikingTopologyRefiner(nn.Module):
    """Refine coarse segmentation logits through event-gated recurrent updates.

    Firing rates and post-reset membrane statistics are detached scalars.
    MPD modes also report a list of surrogate widths, one per time step.
    """

    def __init__(
        self,
        T=4,
        feature_channels=16,
        hidden_channels=16,
        surrogate_mode="atan",
        topo_alpha=1.0,
    ):
        super().__init__()
        if not isinstance(T, int) or isinstance(T, bool) or T < 1:
            raise ValueError("T must be a positive integer")
        if feature_channels != 16:
            raise ValueError("feature_channels must be 16 (fixed 19-channel input)")
        if (not isinstance(hidden_channels, int)
                or isinstance(hidden_channels, bool) or hidden_channels < 1):
            raise ValueError("hidden_channels must be a positive integer")
        self.T = T
        self.feature_channels = feature_channels
        self.hidden_channels = hidden_channels
        if surrogate_mode not in ('atan', 'mpd', 'topo_mpd'):
            raise ValueError("surrogate_mode must be 'atan', 'mpd' or 'topo_mpd'")
        if not math.isfinite(topo_alpha) or topo_alpha < 0:
            raise ValueError('topo_alpha must be finite and nonnegative')
        self.topo_alpha = float(topo_alpha)
        self.surrogate_mode = surrogate_mode
        self.encoder = nn.Conv2d(19, hidden_channels, 3, padding=1, bias=True)
        lif_kwargs = dict(
            tau=2.0, v_threshold=1.0, v_reset=0.0,
            detach_reset=False,
            step_mode="s",
        )
        self.lif = (
            neuron.LIFNode(surrogate_function=surrogate.ATan(), **lif_kwargs)
            if surrogate_mode == 'atan'
            else MPDLIFNode(
                topology_aware=surrogate_mode == 'topo_mpd',
                topo_alpha=topo_alpha,
                **lif_kwargs,
            )
        )
        self.decoder = nn.Conv2d(hidden_channels, 1, 3, padding=1, bias=True)

    def reset_state(self):
        """Clear the spiking neuron's persistent membrane state."""
        functional.reset_net(self)

    def forward(self, features, coarse_logits, event_logits, uncertainty):
        refined_logits, stats, _ = self._forward_impl(
            features, coarse_logits, event_logits, uncertainty)
        return refined_logits, stats

    def forward_with_spike_rate(self, features, coarse_logits, event_logits, uncertainty):
        """Also return the differentiable mean over time, batch, channels and H/W."""
        return self._forward_impl(features, coarse_logits, event_logits, uncertainty)

    def _forward_impl(self, features, coarse_logits, event_logits, uncertainty):
        functional.reset_net(self)
        inputs = (
            ("features", features, 16),
            ("coarse_logits", coarse_logits, 1),
            ("event_logits", event_logits, 1),
            ("uncertainty", uncertainty, 1),
        )
        for name, tensor, channels in inputs:
            if (tensor.ndim != 4 or tensor.shape[1] != channels
                    or any(size == 0 for size in tensor.shape)):
                raise ValueError(
                    f"{name} must have nonempty shape (B, {channels}, H, W); "
                    f"got {tuple(tensor.shape)}"
                )
        for name, tensor, _ in inputs[1:]:
            if (tensor.shape[0] != features.shape[0]
                    or tensor.shape[2:] != features.shape[2:]):
                raise ValueError(f"{name} batch/H/W must match features")

        event_prob = torch.sigmoid(event_logits)
        if self.surrogate_mode == 'topo_mpd':
            self.lif.event_prob = event_prob.detach()
        z_t = coarse_logits
        firing_rates = []
        membranes = []
        for _ in range(self.T):
            p_t = torch.sigmoid(z_t)
            x_t = torch.cat([features, p_t, event_prob, uncertainty], dim=1)
            current = self.encoder(x_t)
            spikes = self.lif(current)
            delta_logits = self.decoder(spikes)
            z_t = z_t + event_prob * delta_logits
            firing_rates.append(spikes.mean())
            membranes.append(self.lif.v.detach().clone())

        spike_rate = torch.stack(firing_rates).mean()
        firing_rate = spike_rate.detach()
        membrane = torch.stack(membranes)
        stats = {
            "layer_firing_rate": firing_rate,
            "total_firing_rate": firing_rate,
            "membrane_mean": membrane.mean(),
            "membrane_std": membrane.std(unbiased=False),
        }
        if self.surrogate_mode in ('mpd', 'topo_mpd'):
            stats.update(self.lif.mpd_stats())
        return z_t, stats, spike_rate
