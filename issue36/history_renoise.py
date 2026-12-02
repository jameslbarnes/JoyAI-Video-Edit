"""Re-noise a finished chunk's latent before computing the KV that the next
chunk attends to (the "previous chunk" history entry). The sink chunk's KV is
left clean.

Instead of storing history KV from the clean output at timestep 0, store it
from a lightly noised copy at timestep sigma * 1000 (flow-matching convention:
x_sigma = (1 - sigma) * clean + sigma * noise).

Two modes:
  full  noise the whole latent
  fine  replace only the fine detail (latent minus a 5x5 binomial blur) with
        noise of the same energy; broad shapes are stored unchanged

Usage inside the streaming loop, where `clean` is the chunk's final denoised
latent of shape (B, C, T, H, W):

    latents, timestep = noisy_history_latents(clean, sigma=0.2, generator=g, mode='fine')
    # run the DiT's KV-store pass on `latents` at `timestep` instead of on
    # `clean` at timestep 0

What we measured with it is in README.md. Requires torch.
"""
import torch


def latent_blur(x):
    """5x5 binomial blur over the spatial dims of a (B, C, T, H, W) latent."""
    b, c, t, h, w = x.shape
    k1 = torch.tensor([1., 4., 6., 4., 1.], dtype=x.dtype, device=x.device) / 16.0
    kernel = (k1[:, None] * k1[None, :]).expand(c, 1, 5, 5).contiguous()
    flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    out = torch.nn.functional.conv2d(
        torch.nn.functional.pad(flat, (2, 2, 2, 2), mode='replicate'), kernel, groups=c)
    return out.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


def unit_fine_noise(shape, generator, device):
    """High-pass Gaussian noise normalized to unit std."""
    n = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
    high = n - latent_blur(n)
    return high / high.std().clamp_min(1e-6)


def mix_history(clean32, noise32, sigma, fine):
    """At sigma 0 the result equals clean32 in both modes."""
    if fine:
        high = clean32 - latent_blur(clean32)
        return clean32 + sigma * (noise32 * high.std() - high)
    return clean32 * (1 - sigma) + noise32 * sigma


def noisy_history_latents(clean, sigma, generator=None, mode='fine'):
    """Returns (latents, timestep) for the history KV store."""
    if sigma <= 0:
        return clean, 0.0
    fine = mode == 'fine'
    noise = (unit_fine_noise(clean.shape, generator, clean.device) if fine
             else torch.randn(clean.shape, generator=generator, device=clean.device, dtype=torch.float32))
    return mix_history(clean.float(), noise, sigma, fine).to(clean.dtype), sigma * 1000.0
