"""Photobleaching forward model.

Frame n, of duration T and starting at t_n, records

    S_n(nu) = S(nu) T + sum_i w_i B_i(nu) exp(-lambda_i t_n) (1 - exp(-lambda_i T)) / lambda_i

with S the Raman spectrum (counts/s), B_i the fluorophore spectra, w_i their abundances and lambda_i their
bleaching rates. The model is parametrised by the amplitudes a_i = w_i (1 - exp(-lambda_i T)) / lambda_i.
bleachlib.physics is the NumPy version used to synthesise data.
"""

import torch


def render(raman, bases, amplitudes, decay_rates, times, frame_duration):
    """Noise-free frames in counts per frame, [B, W, T].

    raman [B, W] counts/s; bases [F, W] or [B, F, W]; amplitudes and decay_rates [B, F]; times [T] frame
    starts in s.
    """
    decay = torch.exp(-decay_rates[:, None, :] * times[None, :, None])  # [B, T, F]
    bases = bases if bases.dim() == 3 else bases[None]
    fluorescence = decay @ (amplitudes[:, :, None] * bases)  # [B, T, W]
    return (fluorescence + raman[:, None, :] * frame_duration).transpose(1, 2)
