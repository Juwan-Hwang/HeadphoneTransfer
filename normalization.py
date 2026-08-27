"""
Reference Normalization Module
Aligns frequency responses to a common reference baseline (e.g. 1 kHz = 0 dB, mean SPL, or custom frequency).
"""

import numpy as np


def normalize_response(
    freq: np.ndarray,
    db: np.ndarray,
    mode: str = "1k",
    ref_freq: float = 1000.0
) -> tuple[np.ndarray, float]:
    """
    Normalize frequency response curve according to the specified mode.
    
    Modes:
        - '1k' / 'freq': Offset response so that response at `ref_freq` (default 1000 Hz) is 0.0 dB.
        - 'mean': Offset response so that the average SPL between 200 Hz and 4000 Hz is 0.0 dB.
        - 'none' / 'raw': No normalization offset applied (respects original absolute dB SPL).
        
    Returns:
        normalized_db: np.ndarray
        offset_db: float (The dB amount subtracted from original curve)
    """
    mode = str(mode).strip().lower()

    if mode in ["none", "raw", "off", "absolute"]:
        return db.copy(), 0.0

    if mode in ["mean", "avg", "speech"]:
        # Average mid-band response (200 Hz - 4000 Hz)
        mid_mask = (freq >= 200.0) & (freq <= 4000.0)
        if np.any(mid_mask):
            offset = float(np.mean(db[mid_mask]))
        else:
            offset = float(np.mean(db))
        return db - offset, offset

    # Default: Specific reference frequency (1kHz)
    ref_val = float(np.interp(np.log10(ref_freq), np.log10(freq), db))
    return db - ref_val, ref_val
