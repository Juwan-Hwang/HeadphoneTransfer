"""
Preamp & Headroom Calculator
"""

import numpy as np


def calculate_preamp(transfer_db: np.ndarray, headroom_db: float = 0.0) -> float:
    """
    Calculate recommended digital attenuation (preamp) to prevent clipping in Equalizer APO.
    
    Args:
        transfer_db: The EQ curve in dB
        headroom_db: Additional safety headroom (default: 0.0 dB)
        
    Returns:
        Recommended negative preamp value in dB (e.g. -13.93)
    """
    max_boost = float(np.max(transfer_db))
    if max_boost > 0:
        return -(max_boost + headroom_db)
    return -headroom_db
