"""Adaptive surrogate gradients inspired by jqjiang1999/MPD-AGL (Apache-2.0).

This independent implementation uses relative membrane dispersion and omits
tdBN. It is not an exact reproduction of MPD-AGL and contains no copied
third-party source code.
"""

import math
import torch
from torch import nn
from spikingjelly.activation_based import neuron, surrogate


class _RectangularSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, offset, width, weight):
        ctx.save_for_backward(offset, width.detach(), weight.detach())
        return surrogate.heaviside(offset)

    @staticmethod
    def backward(ctx, grad_output):
        offset, width, weight = ctx.saved_tensors
        support = offset.abs() < width / 2
        # A zero-dispersion width has an empty strict support. Avoid 0/0
        # without changing that width or introducing a width clamp.
        denominator = torch.where(width == 0, torch.ones_like(width), width)
        return grad_output * support.to(grad_output) / denominator * weight, None, None


class MPDSurrogate(nn.Module):
    """Hard spike for offset >= 0; detached rectangular backward window."""

    def forward(self, offset, width):
        return _RectangularSpike.apply(offset, width.detach(), offset.new_tensor(1.0))


class TopologyMPDSurrogate(nn.Module):
    """Detached spatial event weighting changes only backward amplitude."""

    def __init__(self, topo_alpha=1.0):
        super().__init__()
        if not math.isfinite(topo_alpha) or topo_alpha < 0:
            raise ValueError('topo_alpha must be finite and nonnegative')
        self.topo_alpha = float(topo_alpha)

    def forward(self, offset, width, event_prob):
        weight = 1 + self.topo_alpha * event_prob.detach()
        return _RectangularSpike.apply(offset, width.detach(), weight)


class MPDLIFNode(neuron.LIFNode):
    """LIF neuron with a membrane-dispersion-based surrogate gradient."""

    def __init__(self, topology_aware=False, topo_alpha=1.0, **kwargs):
        surrogate_function = TopologyMPDSurrogate(topo_alpha) if topology_aware else MPDSurrogate()
        super().__init__(surrogate_function=surrogate_function, **kwargs)
        self.topology_aware = topology_aware
        self.topo_alpha = topo_alpha
        self.register_memory('event_prob', None)
        self.w0 = 1.0
        self.epsilon = 1e-6
        self.register_memory('sigma_ref', None)
        self.register_memory('mpd_timestep', 0)
        self.register_memory('width_history', [])
        self.register_memory('support_history', [])

    def neuronal_fire(self):
        membrane = self.v
        sigma = membrane.detach().std(unbiased=False)
        if self.sigma_ref is None:
            self.sigma_ref = sigma
        width = self.w0 * sigma / self.sigma_ref.clamp_min(self.epsilon)
        self.mpd_timestep += 1
        self.width_history.append(width)
        self.support_history.append(
            ((membrane.detach() - self.v_threshold).abs() < width / 2).float().mean())
        if self.topology_aware:
            if self.event_prob is None:
                raise RuntimeError('topo_mpd requires the current batch event_prob')
            return self.surrogate_function(membrane - self.v_threshold, width, self.event_prob)
        return self.surrogate_function(membrane - self.v_threshold, width)

    def single_step_forward(self, x):
        # Use the library's charge/fire/reset sequence also in eval mode so
        # neuronal_fire observes the true membrane, bypassing only eval fusion.
        return neuron.BaseNode.single_step_forward(self, x)

    def mpd_stats(self):
        widths = torch.stack(self.width_history).detach()
        stats = {
            'mpd_widths': widths.tolist(),
            'mpd_width_min': widths.min(),
            'mpd_width_mean': widths.mean(),
            'mpd_width_max': widths.max(),
            'mpd_gradient_support_ratio': torch.stack(self.support_history).mean().detach(),
        }
        if self.topology_aware:
            weight = 1 + self.topo_alpha * self.event_prob.detach()
            stats.update(topo_alpha=widths.new_tensor(self.topo_alpha),
                         topo_gradient_weight_mean=weight.mean(),
                         topo_gradient_weight_max=weight.max())
        return stats
