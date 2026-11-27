"""MIT upstream definitions from nii-yamagishilab/MoE-AntiDeepfake; see LICENSE."""

import librosa
import numpy as np
import pysptk
import scipy
from scipy.fft import ifft


def get_lsf(waveform, order=10, frame_length=400, hop_length=160):
    """
    Computes Line Spectral Frequencies (LSF) from a waveform.

    Args:
        waveform (np.ndarray): Input signal of shape (L,).
        order (int): The order of the LPC analysis.
        frame_length (int): Length of each windowed frame.
        hop_length (int): Number of samples between successive frames.

    Returns:
        np.ndarray: LSF coefficients of shape (NumFrames, order).
    """
    # Ensure waveform is float64 (standard for SPTK C-wrappers)
    waveform = waveform.astype(np.float64)

    # 1. Framing
    # Instead of util.frame, we'll use a list comprehension for reliability
    frames = [waveform[i:i + frame_length] for i in range(0, len(waveform) - frame_length, hop_length)]
    frames = np.stack(frames)

    # 2. Scipy Windowing
    # 'blackman' is standard, but 'hamming' or 'hann' are also common
    window = scipy.signal.get_window('blackman', frame_length, fftbins=False)
    windowed_frames = frames * window

    # 3. LPC Analysis
    # Note: lpc returns (order + 1) coefficients
    lpc_coeffs = pysptk.lpc(windowed_frames, order)

    # 4. Convert LPC to LSF
    try:
        # 2. Attempt conversion
        lsf = pysptk.lpc2lsp(lpc_coeffs)
        return lsf
    except RuntimeError:
        # 3. Fallback: If it fails, the filter was likely unstable.
        # We can 'stabilize' it by slightly moving roots inside the circle
        # (Often called bandwidth expansion)
        gamma = 0.9
        lpc_stable = lpc_coeffs * (gamma ** np.arange(lpc_coeffs.shape[1]))
        return pysptk.lpc2lsp(lpc_stable)

    return lsf

def extract_phase_features(y, sr, win_length=512, hop_length=256, n_fft=None):
    """
    Extracts a comprehensive suite of phase-domain representations from a speech signal.

    This function computes the instantaneous phase, unwrapped phase, Group Delay (GD).

    Args:
        y (np.ndarray):
            The input audio time-series (1D array).
        sr (int):
            The sampling rate of the input signal.
        win_length (int, optional):
            The number of samples in an analysis window. Defaults to 512
        hop_length (int, optional):
            The number of samples between successive frames. Defaults to 256.
        n_fft (int, optional):
            The number of FFT bins. Larger values provide higher frequency
            resolution. Defaults to win_length

    Returns:
        dict: A dictionary containing:
            - 'phase': Raw wrapped phase in range [-pi, pi], (T, n_fft/2+1)
            - 'unwrapped': Phase with 2pi discontinuities removed, (T, n_fft/2+1)
            - 'group_delay': tandard group delay (time-weighted method), (T, n_fft/2+1)
    """
    # 1. Standard STFT and Phase
    if n_fft is None:
        n_fft = win_length
    stft = librosa.stft(y, n_fft=n_fft, win_length=win_length, hop_length=hop_length)
    magnitude = np.abs(stft)
    phase = np.angle(stft)

    # 2. Unwrapped Phase
    # Unwrapping across the frequency axis (axis=0)
    unwrapped_phase = np.unwrap(phase, axis=0)

    # Compute the derivative along the frequency axis
    # np.diff calculates phase[f+1] - phase[f]
    d_phi = np.diff(unwrapped_phase, axis=0)

    # 3. Define the frequency step (delta_omega)
    # delta_omega = 2 * pi * (df / sr) where df is sr/n_fft
    # This simplifies to 2 * pi / n_fft
    d_omega = 2 * np.pi / n_fft

    # 4. Calculate Group Delay: GD = -d_phi / d_omega
    # Result is in samples. Divide by 'sr' to get seconds.
    group_delay_samples = -(d_phi / d_omega)

    # Since np.diff reduces the dimension by 1, we pad it back
    # to match the original STFT shape
    group_delay = np.pad(group_delay_samples, ((0, 1), (0, 0)), mode='edge')

    return {
        "phase": phase.T,
        "unwrapped": unwrapped_phase.T,
        "group_delay": group_delay.T,
    }

def apply_lsf_mod(lsf, sigma=2.0):
    """
    Simulates oversmoothing on LSFs along the temporal axis.

    Args:
        lsf (np.ndarray): LSF array of shape (NumFrames, Order).
        sigma (float): Smoothing strength. Higher values = more oversmoothing.

    Returns:
        np.ndarray: The smoothed LSF coefficients.
    """
    # We apply the filter along axis 0 (the temporal/frame axis)
    # This blurs the transition of each individual LSF over time
    smoothed_lsf = scipy.ndimage.gaussian_filter1d(lsf, sigma=sigma, axis=0)

    # Ensure the LSF ordering property is maintained (stability)
    # LSFs must be strictly increasing: 0 < w1 < w2 ... < pi
    smoothed_lsf = np.sort(smoothed_lsf, axis=1)

    return smoothed_lsf

def stft_to_min_phase(y, sr, win_length=512, hop_length=256, n_fft=None, *, degrade=True):
    """ y_min_phase = stft_to_min_phase(y, sr, win_length=512, hop_length=256, n_fft=None)

    input
    -----
      y: signal, np.array
      sr: int, sampling rate (Hz)
      win_length: int, window length, (512)
      hop_length: int, hope length, (256)
      n_fft: int, number of fft points

    output
    ------
      y_min_phase: signal, minimum phased, np.array, (T, n_fft//2+1)
    """
    if n_fft is None:
        n_fft = win_length
        # 1. Get the Magnitude Spectrum (discarding original phase)
    stft = librosa.stft(y, n_fft=n_fft, win_length=win_length, hop_length=hop_length)
    if not degrade:
        return librosa.istft(stft, hop_length=hop_length, win_length=win_length, length=len(y))
    mag = np.abs(stft)

    # Initialize a buffer for the new minimum phase STFT
    min_phase_stft = np.zeros_like(stft, dtype=complex)

    # 2. Create the full symmetric spectrum (Mirroring)
    # Concatenate the magnitude bins to represent a full N-point FFT
    full_mag = np.vstack([mag, mag[-2:0:-1, :]])  # Shape: (N, T)

    # 3. Batch Real Cepstrum
    # axis=0 applies the transform across the frequency bins for every frame
    log_mag = np.log(full_mag + 1e-12)
    real_cepstrum = ifft(log_mag, axis=0).real

    # 4. Create a Vectorized Lifter (Window)
    n = full_mag.shape[0]
    window = np.zeros((n, 1))  # Column vector for broadcasting
    window[0] = 1
    window[n // 2] = 1
    window[1:n // 2] = 2

    # 5. Apply Window and Transform back (all frames at once)
    # Broadcasting across time axis
    min_phase_cepstrum = real_cepstrum * window
    complex_spec = np.exp(scipy.fft.fft(min_phase_cepstrum, axis=0))

    # 6. Extract positive frequencies and reconstruct
    min_phase_stft = complex_spec[:n_fft // 2 + 1, :].astype(stft.dtype)

    # Reconstruct the time-domain signal
    y_min_phase = librosa.istft(
        min_phase_stft, hop_length=hop_length, win_length=win_length, length=len(y)
    )

    return y_min_phase.T

def extract_proxy_scalars_LSF(feat, lsf_order=21):
    feats = []

    spacing = np.diff(feat, axis=1)  # [T x (order-1)]
    feats.append(spacing.mean())
    feats.append(spacing.std())
    feats.append(spacing.min())
    feats.append(spacing.var())

    spacing_dt = np.diff(spacing, axis=0)
    feats.append(np.abs(spacing_dt).mean())
    feats.append(np.abs(spacing_dt).std())

    delta_t = np.diff(feat, axis=0)
    feats.append(np.abs(delta_t).mean())
    feats.append(np.abs(delta_t).std())
    feats.append(np.abs(delta_t).max())

    delta2_t = feat[2:] - 2*feat[1:-1] + feat[:-2]
    feats.append(np.abs(delta2_t).mean())
    feats.append(np.abs(delta2_t).std())

    var_per_coeff = feat.var(axis=0)
    feats.append(var_per_coeff.mean())
    feats.append(var_per_coeff.std())

    return np.array(feats, dtype=np.float32)
