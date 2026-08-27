"""
Fractional Octave Smoothing for Frequency Responses
"""

import numpy as np


def fractional_octave_smoothing(freq: np.ndarray, db: np.ndarray, fraction: float = 1/24) -> np.ndarray:
    """
    Apply fractional octave smoothing (e.g. 1/48, 1/24, 1/12, 1/6, 1/3) in log2-frequency space.
    
    Args:
        freq: Frequency array in Hz
        db: Response array in dB
        fraction: Octave fraction (e.g. 1/24). If 0 or None, returns original array unchanged.
    
    Returns:
        Smoothed dB array
    """
    if fraction is None or fraction <= 0:
        return db.copy()

    log2_f = np.log2(np.maximum(freq, 1e-3))
    smoothed = np.zeros_like(db)

    # Gaussian kernel width in octaves (FWHM = fraction)
    # sigma = FWHM / (2 * sqrt(2 * ln(2)))
    sigma = fraction / 2.354820045

    for i, f_center in enumerate(log2_f):
        # Distance in octaves
        dist = log2_f - f_center
        # Gaussian weights
        weights = np.exp(-0.5 * (dist / sigma) ** 2)
        total_w = np.sum(weights)
        if total_w > 0:
            smoothed[i] = np.sum(weights * db) / total_w
        else:
            smoothed[i] = db[i]

    return smoothed


def parse_smoothing_arg(val: str | float | None) -> float:
    """
    Parse smoothing argument from string like '1/24', '1/12', '0', 'none', 'scientific', 'listening'.
    """
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    
    val = str(val).strip().lower()
    if val in ["0", "none", "off", "scientific", "exact"]:
        return 0.0
    if val in ["listening", "smooth"]:
        return 1/24
    if "/" in val:
        num, denom = val.split("/", 1)
        return float(num) / float(denom)
    return float(val)
