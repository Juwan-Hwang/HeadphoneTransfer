"""
EQ Export Module
Exports transfer curves into Equalizer APO, Wavelet GraphicEQ, and Summary JSON formats.
"""

import os
import json
import numpy as np
import pandas as pd


def export_equalizer_apo_config(output_path: str, wav_filename: str, preamp_db: float) -> None:
    """Export Equalizer APO configuration file."""
    content = f"""# Equalizer APO Configuration
# HeadphoneTransfer: Source -> Target Matching
Preamp: {preamp_db:.1f} dB
Convolution: {wav_filename}
Channel: all
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")


def export_graphic_eq(output_path: str, freq: np.ndarray, transfer_db: np.ndarray) -> None:
    """
    Export GraphicEQ format (compatible with Wavelet on Android and Equalizer APO).
    """
    # Sample down to ~128 well-spaced log points for clean GraphicEQ import
    sample_freqs = np.geomspace(20.0, 20000.0, 127)
    sample_gains = np.interp(np.log10(sample_freqs), np.log10(freq), transfer_db)

    # Format: GraphicEQ: 20 0.0; 25 0.5; ...
    pairs = [f"{f:.1f} {g:.2f}" for f, g in zip(sample_freqs, sample_gains)]
    graphic_eq_str = "GraphicEQ: " + "; ".join(pairs)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(graphic_eq_str + "\n")


def export_parametric_eq(output_path: str, freq: np.ndarray, transfer_db: np.ndarray, preamp_db: float) -> None:
    """
    Export 10-band standard fixed frequency peaking EQ approximations for hardware / mobile players.
    """
    fixed_freqs = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
    gains = np.interp(np.log10(fixed_freqs), np.log10(freq), transfer_db)

    lines = [
        f"Preamp: {preamp_db:.1f} dB",
        "# 10-Band Fixed Frequency Parametric / Graphic EQ (Approximation)"
    ]
    for i, (f, g) in enumerate(zip(fixed_freqs, gains), 1):
        lines.append(f"Filter {i}: ON PK Fc {f:5.0f} Hz Gain {g:+6.2f} dB Q 1.41")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def export_summary_json(
    output_path: str,
    source_name: str,
    target_name: str,
    preamp_db: float,
    max_boost_db: float,
    max_cut_db: float,
    rms_error_db: float,
    taps: int,
    sample_rate: int,
    phase_mode: str
) -> None:
    """Export clean summary JSON."""
    summary = {
        "source_headphone": source_name,
        "target_headphone": target_name,
        "recommended_preamp_db": round(preamp_db, 2),
        "max_boost_db": round(max_boost_db, 2),
        "max_cut_db": round(max_cut_db, 2),
        "fir_reconstruction_error_rms_db": round(rms_error_db, 4),
        "fir_configuration": {
            "taps": taps,
            "sample_rate_hz": sample_rate,
            "phase_mode": phase_mode
        }
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
