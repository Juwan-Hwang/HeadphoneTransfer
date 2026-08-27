"""
FIR Filter Generator & Verifier
Generates exact Minimum-Phase or Linear-Phase FIR impulse responses.
"""

import hashlib
import numpy as np
import soundfile as sf
from scipy.signal import freqz
from scipy.signal.windows import tukey
from smoothing import fractional_octave_smoothing
from normalization import normalize_response


def compute_file_sha256(path: str) -> str:
    """Calculate SHA256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_band_metrics(freq: np.ndarray, error_db: np.ndarray) -> dict:
    """
    Compute RMS and Max error across standard acoustic frequency bands.
    """
    bands = {
        "sub_bass_20_60hz": (20.0, 60.0),
        "bass_60_250hz": (60.0, 250.0),
        "midrange_250_5000hz": (250.0, 5000.0),
        "treble_5000_10000hz": (5000.0, 10000.0),
        "air_10000_20000hz": (10000.0, 20000.0)
    }
    band_results = {}
    for name, (f_min, f_max) in bands.items():
        mask = (freq >= f_min) & (freq <= f_max)
        if np.any(mask):
            err_sub = error_db[mask]
            band_results[name] = {
                "range_hz": [f_min, f_max],
                "rms_error_db": round(float(np.sqrt(np.mean(err_sub ** 2))), 4),
                "max_error_db": round(float(np.max(np.abs(err_sub))), 4)
            }
    return band_results


def compute_transfer_curve(
    source_freq: np.ndarray,
    source_db: np.ndarray,
    target_freq: np.ndarray,
    target_db: np.ndarray,
    smoothing_fraction: float = 0.0,
    norm_mode: str = "1k",
    ref_freq: float = 1000.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Normalize inputs to common reference baseline, interpolate target onto source grid,
    and compute Transfer = Target - Source.
    
    Returns:
        eval_freq: Common evaluation frequency grid
        norm_source_db: Normalized source dB
        norm_target_db: Normalized (optionally smoothed) target dB
        transfer_db: Target - Source in dB
        s_offset: Source normalization offset (dB)
        t_offset: Target normalization offset (dB)
    """
    # 1. Reference Normalization
    norm_s, s_offset = normalize_response(source_freq, source_db, mode=norm_mode, ref_freq=ref_freq)
    norm_t, t_offset = normalize_response(target_freq, target_db, mode=norm_mode, ref_freq=ref_freq)

    eval_freq = source_freq

    # 2. Interpolate target to match source frequencies in log domain
    aligned_target = np.interp(
        np.log10(eval_freq),
        np.log10(target_freq),
        norm_t,
        left=norm_t[0],
        right=norm_t[-1]
    )

    # 3. Optional fractional octave smoothing
    if smoothing_fraction > 0:
        aligned_target = fractional_octave_smoothing(eval_freq, aligned_target, smoothing_fraction)

    transfer_db = aligned_target - norm_s
    return eval_freq, norm_s, aligned_target, transfer_db, s_offset, t_offset


def minimum_phase_fir(
    transfer_freq: np.ndarray,
    transfer_db: np.ndarray,
    taps: int = 16384,
    sample_rate: int = 48000,
    fft_size: int = 65536
) -> np.ndarray:
    """
    Generate minimum-phase FIR filter using discrete real cepstrum decomposition.
    """
    fft_freq = np.linspace(0, sample_rate / 2, fft_size // 2 + 1)

    interp_db = np.interp(
        np.log10(np.maximum(fft_freq, 20)),
        np.log10(transfer_freq),
        transfer_db,
        left=transfer_db[0],
        right=transfer_db[-1]
    )

    magnitude = 10 ** (interp_db / 20)

    # Full symmetric log-magnitude spectrum
    log_mag_pos = np.log(np.maximum(magnitude, 1e-12))
    log_mag_neg = log_mag_pos[1:-1][::-1]
    full_log_mag = np.concatenate([log_mag_pos, log_mag_neg])

    # Real Cepstrum (IFFT of symmetric log magnitude)
    cepstrum = np.fft.ifft(full_log_mag).real

    # Minimum-phase causal liftering (analytic signal in cepstral domain)
    c_min = np.zeros_like(cepstrum)
    c_min[0] = cepstrum[0]
    c_min[1 : fft_size // 2] = 2 * cepstrum[1 : fft_size // 2]
    c_min[fft_size // 2] = cepstrum[fft_size // 2]

    # Minimum-phase complex frequency response
    H_min = np.exp(np.fft.fft(c_min))
    impulse = np.fft.ifft(H_min).real

    # Truncate to user-specified taps length
    return impulse[:taps]


def linear_phase_fir(
    transfer_freq: np.ndarray,
    transfer_db: np.ndarray,
    taps: int = 16384,
    sample_rate: int = 48000,
    fft_size: int = 65536
) -> np.ndarray:
    """
    Generate Linear-Phase FIR filter (Constant group delay tau = (taps-1)/(2*fs), no frequency dispersion).
    Uses symmetric frequency sampling with Tukey window tapering to suppress truncation ripples.
    """
    fft_freq = np.linspace(0, sample_rate / 2, fft_size // 2 + 1)

    interp_db = np.interp(
        np.log10(np.maximum(fft_freq, 20)),
        np.log10(transfer_freq),
        transfer_db,
        left=transfer_db[0],
        right=transfer_db[-1]
    )

    magnitude = 10 ** (interp_db / 20)

    # Exact linear phase delay
    delay = (taps - 1) / 2.0
    k = np.arange(fft_size // 2 + 1)
    phase = -2.0 * np.pi * k * delay / fft_size

    # Symmetrical complex spectrum
    H_pos = magnitude * np.exp(1j * phase)
    H_full = np.concatenate([H_pos, np.conj(H_pos[1:-1][::-1])])

    # Time-domain impulse response
    impulse_full = np.fft.ifft(H_full).real
    impulse_cut = impulse_full[:taps]

    # Apply symmetric Tukey window (5% cosine taper on edges, 90% flat passband)
    w_tukey = tukey(taps, alpha=0.05)
    return impulse_cut * w_tukey


def generate_fir(
    transfer_freq: np.ndarray,
    transfer_db: np.ndarray,
    taps: int = 16384,
    sample_rate: int = 48000,
    phase: str = "minimum"
) -> np.ndarray:
    """
    Generate FIR filter coefficients with specified phase mode ('minimum' or 'linear').
    """
    if phase.lower() in ["linear", "lin"]:
        return linear_phase_fir(transfer_freq, transfer_db, taps=taps, sample_rate=sample_rate)
    return minimum_phase_fir(transfer_freq, transfer_db, taps=taps, sample_rate=sample_rate)


def verify_fir_sparse(
    impulse: np.ndarray,
    source_freq: np.ndarray,
    source_db: np.ndarray,
    target_db: np.ndarray,
    sample_rate: int = 48000,
    n_eval_points: int = 131072
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, dict]:
    """
    Evaluate FIR response on the original sparse measurement grid.
    """
    w, h = freqz(impulse, worN=n_eval_points, fs=sample_rate)
    fir_db = 20 * np.log10(np.maximum(np.abs(h), 1e-12))

    fir_at_meas = np.interp(source_freq, w, fir_db)
    predicted_db = source_db + fir_at_meas
    error_db = predicted_db - target_db

    max_err = float(np.max(np.abs(error_db)))
    rms_err = float(np.sqrt(np.mean(error_db ** 2)))
    band_metrics = compute_band_metrics(source_freq, error_db)

    return fir_at_meas, predicted_db, error_db, max_err, rms_err, band_metrics


def verify_fir_dense(
    impulse: np.ndarray,
    source_freq: np.ndarray,
    source_db: np.ndarray,
    target_freq: np.ndarray,
    target_db: np.ndarray,
    sample_rate: int = 48000,
    n_dense_points: int = 65536,
    n_eval_points: int = 131072
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, dict]:
    """
    Evaluate continuous reconstruction across a dense logarithmic frequency grid (20 Hz ~ 20,000 Hz).
    """
    dense_freq = np.geomspace(20.0, 20000.0, n_dense_points)
    s_dense = np.interp(np.log10(dense_freq), np.log10(source_freq), source_db)
    t_dense = np.interp(np.log10(dense_freq), np.log10(target_freq), target_db)

    w, h = freqz(impulse, worN=n_eval_points, fs=sample_rate)
    fir_db = 20 * np.log10(np.maximum(np.abs(h), 1e-12))
    fir_dense = np.interp(dense_freq, w, fir_db)

    predicted_dense = s_dense + fir_dense
    error_dense = predicted_dense - t_dense

    dense_max_err = float(np.max(np.abs(error_dense)))
    dense_rms_err = float(np.sqrt(np.mean(error_dense ** 2)))
    band_metrics = compute_band_metrics(dense_freq, error_dense)

    return dense_freq, s_dense, fir_dense, predicted_dense, t_dense, error_dense, dense_max_err, dense_rms_err, band_metrics


def save_fir_wav(path: str, impulse: np.ndarray, sample_rate: int = 48000) -> None:
    """
    Save impulse response as 32-bit Float WAV.
    """
    sf.write(path, impulse.astype(np.float32), sample_rate, subtype="FLOAT")
