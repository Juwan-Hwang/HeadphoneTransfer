"""
Visualizer Module for Headphone Transfer
Generates publication-quality frequency response and verification plots.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_transfer_report(
    output_image_path: str,
    source_name: str,
    target_name: str,
    freq: np.ndarray,
    source_db: np.ndarray,
    target_db: np.ndarray,
    predicted_db: np.ndarray,
    transfer_db: np.ndarray,
    error_db: np.ndarray,
    max_err: float,
    rms_err: float,
    preamp_db: float,
    taps: int,
    phase_mode: str,
    smoothing_fraction: float
) -> None:
    """
    Generate a comprehensive 2-panel comparison chart.
    """
    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(12, 9),
        gridspec_kw={"height_ratios": [2.2, 1.2]},
        dpi=300
    )
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig.patch.set_facecolor("#FFFFFF")

    # -------------------------------------------------------------
    # Panel 1: Frequency Response Comparison
    # -------------------------------------------------------------
    ax1.plot(freq, source_db, color="#E74C3C", label=f"Source: {source_name}", linewidth=2.0, alpha=0.9)
    ax1.plot(freq, target_db, color="#2980B9", label=f"Target: {target_name}", linewidth=2.5, linestyle="--", alpha=0.95)
    ax1.plot(freq, predicted_db, color="#27AE60", label=f"Predicted: Source + FIR ({phase_mode.capitalize()} Phase)", linewidth=1.5, alpha=0.9)

    ax1.fill_between(freq, source_db, target_db, color="#BDC3C7", alpha=0.25, label="Transfer Difference")

    ax1.set_xscale("log")
    ax1.set_xlim(20, 20000)
    ax1.set_xticks([20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000])
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.set_ylabel("Normalized Amplitude (dB @ 1kHz)", fontsize=11, fontweight="bold")
    ax1.set_title(f"Headphone Transfer: {source_name}  ->  {target_name}", fontsize=14, fontweight="bold", pad=12)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9, facecolor="#F8F9F9", edgecolor="#BDC3C7", fontsize=10)
    ax1.grid(True, which="both", linestyle=":", linewidth=0.7, alpha=0.7)

    # -------------------------------------------------------------
    # Panel 2: Transfer Curve & Residual Error
    # -------------------------------------------------------------
    ax2.plot(freq, transfer_db, color="#8E44AD", label="Transfer EQ (Target - Source)", linewidth=1.8)
    ax2.axhline(0, color="#7F8C8D", linestyle="--", linewidth=0.8, alpha=0.7)

    ax2.set_xscale("log")
    ax2.set_xlim(20, 20000)
    ax2.set_xticks([20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000])
    ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax2.set_xlabel("Frequency (Hz)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Transfer EQ (dB)", fontsize=11, fontweight="bold", color="#8E44AD")
    ax2.tick_params(axis="y", labelcolor="#8E44AD")
    ax2.grid(True, which="both", linestyle=":", linewidth=0.7, alpha=0.7)

    # Secondary Y axis for Residual Error
    ax2_err = ax2.twinx()
    ax2_err.plot(freq, error_db, color="#D35400", label="Residual Error (Predicted - Target)", linewidth=1.2, linestyle="-.")
    ax2_err.set_ylabel("Residual Error (dB)", fontsize=11, fontweight="bold", color="#D35400")
    ax2_err.tick_params(axis="y", labelcolor="#D35400")
    ax2_err.set_ylim(-0.5, 0.5)
    ax2_err.axhspan(-0.1, 0.1, color="#2ECC71", alpha=0.1, label="+-0.1 dB Precision Band")

    # Combine legends for panel 2
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_err.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, framealpha=0.9, facecolor="#F8F9F9", edgecolor="#BDC3C7", fontsize=9)

    # -------------------------------------------------------------
    # Info Box in Top Panel
    # -------------------------------------------------------------
    smooth_str = f"1/{int(round(1/smoothing_fraction))} oct" if smoothing_fraction > 0 else "None (Exact/Scientific)"
    stats_text = (
        f"FIR Taps: {taps}\n"
        f"Phase Mode: {phase_mode.capitalize()}\n"
        f"Smoothing: {smooth_str}\n"
        f"Preamp: {preamp_db:.2f} dB\n"
        f"Max Error: {max_err:.4f} dB\n"
        f"RMS Error: {rms_err:.4f} dB"
    )
    ax1.text(
        0.02, 0.05, stats_text,
        transform=ax1.transAxes,
        fontsize=9.5,
        family="monospace",
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#EAEDED", edgecolor="#BDC3C7", alpha=0.9)
    )

    plt.tight_layout()
    plt.savefig(output_image_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
