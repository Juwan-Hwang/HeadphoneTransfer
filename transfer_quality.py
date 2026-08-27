"""
Transfer Quality & Validity Metrics Module
Calculates Normalized Transfer Difficulty Index (TDI) and Transfer Validity Score (TVS).
"""

import numpy as np


def compute_spectral_roughness(freq: np.ndarray, transfer_db: np.ndarray) -> float:
    """
    Calculate spectral roughness / curvature based on the second derivative
    of the transfer curve on a logarithmic frequency axis.
    """
    log_f = np.log10(freq)
    # First derivative (slope in dB / decade)
    d1 = np.gradient(transfer_db, log_f)
    # Second derivative (curvature / slope variation)
    d2 = np.gradient(d1, log_f)
    # Standard deviation of second derivative normalized
    roughness = float(np.std(d2) / 100.0)
    return round(roughness, 4)


def calculate_tdi(transfer_db: np.ndarray, freq: np.ndarray) -> tuple[float, str, dict]:
    """
    Calculate Transfer Difficulty Index (TDI) in normalized range [0.0, 1.0].
    
    Sub-metrics:
    - N_boost: Peak excursion normalized to [0, 20 dB]
    - N_energy: RMS EQ energy normalized to [0, 10 dB]
    - N_roughness: Curvature variation normalized to [0, 1.0]
    
    Weights: Boost (0.40), Energy (0.35), Roughness (0.25)
    """
    max_boost = float(np.max(transfer_db))
    min_cut = float(np.min(transfer_db))
    peak_excursion = float(np.max(np.abs(transfer_db)))
    rms_eq = float(np.sqrt(np.mean(transfer_db ** 2)))
    roughness = compute_spectral_roughness(freq, transfer_db)

    # Min-max normalized components [0.0, 1.0]
    n_boost = float(np.clip(peak_excursion / 20.0, 0.0, 1.0))
    n_energy = float(np.clip(rms_eq / 10.0, 0.0, 1.0))
    n_roughness = float(np.clip(roughness / 1.0, 0.0, 1.0))

    tdi = 0.40 * n_boost + 0.35 * n_energy + 0.25 * n_roughness
    tdi = round(float(tdi), 3)

    if tdi < 0.30:
        difficulty_rating = "Easy (Gentle compensation, low distortion risk)"
    elif tdi < 0.60:
        difficulty_rating = "Moderate (Standard multi-driver IEM transfer)"
    elif tdi < 0.80:
        difficulty_rating = "Hard (High boost/cut, significant headroom required)"
    else:
        difficulty_rating = "Extreme (Violent resonance peaks, acoustic clipping risk)"

    details = {
        "tdi_score": tdi,
        "difficulty_rating": difficulty_rating,
        "max_boost_db": round(max_boost, 2),
        "max_cut_db": round(min_cut, 2),
        "peak_excursion_db": round(peak_excursion, 2),
        "rms_eq_db": round(rms_eq, 2),
        "spectral_roughness": roughness,
        "components": {
            "n_boost": round(n_boost, 3),
            "n_energy": round(n_energy, 3),
            "n_roughness": round(n_roughness, 3)
        }
    }
    return tdi, difficulty_rating, details


def calculate_tvs(
    dense_rms_err: float,
    dense_max_err: float,
    tdi_score: float,
    is_same_rig: bool = True,
    norm_offset_delta: float = 0.0
) -> tuple[float, str, list[str]]:
    """
    Calculate Transfer Validity Score (TVS) in normalized range [0.0, 1.0].
    
    Evaluates whether the transfer is acoustically and mathematically credible.
    
    Deductions based on:
    1. Digital numerical reconstruction error
    2. Rig compatibility (same measurement setup vs cross-database)
    3. Extreme excursion penalty (TDI penalty)
    4. Severe normalization offset discrepancy
    """
    score = 1.0
    limitations = []

    # 1. Numerical Error Penalty (Target: dense RMS < 0.05 dB)
    if dense_rms_err > 0.05:
        penalty = min(0.30, (dense_rms_err - 0.05) * 0.5)
        score -= penalty
        limitations.append(f"Digital reconstruction RMS error ({dense_rms_err:.3f} dB) exceeds laboratory baseline.")

    # 2. Measurement Rig Discrepancy
    if not is_same_rig:
        score -= 0.15
        limitations.append("Cross-rig or disparate database source detected; ear-canal coupler impedance may differ.")

    # 3. High Excursion Penalty (Driver non-linearity risk if TDI > 0.7)
    if tdi_score > 0.70:
        penalty = (tdi_score - 0.70) * 0.4
        score -= penalty
        limitations.append(f"High TDI ({tdi_score:.2f}) indicates severe EQ boost; driver THD/compression risk in physical playback.")

    # 4. Large normalization offset shift (> 3 dB)
    if abs(norm_offset_delta) > 3.0:
        score -= 0.10
        limitations.append(f"Substantial normalization offset delta ({norm_offset_delta:.2f} dB) suggests differing measurement SPL baselines.")

    score = round(max(0.0, min(1.0, float(score))), 3)

    if score >= 0.85:
        confidence = "High Confidence (Strong mathematical & acoustic consistency)"
    elif score >= 0.65:
        confidence = "Moderate Confidence (Plausible transfer, minor coupler/excursion caveats)"
    elif score >= 0.45:
        confidence = "Fair Confidence (Significant cross-rig or high-boost caveats)"
    else:
        confidence = "Low Confidence (High acoustic distortion or data incompatibility risk)"

    return score, confidence, limitations
