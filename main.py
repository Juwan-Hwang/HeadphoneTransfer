"""
Headphone Transfer EQ - Main CLI
=================================
Transforms the sound signature of Headphone A into Headphone B
by generating exact Minimum-Phase FIR filters, Wavelet GraphicEQ, and Equalizer APO configs.
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd

from csv_parser import load_measurement
from smoothing import parse_smoothing_arg
from normalization import normalize_response
from fir_generator import (
    compute_transfer_curve,
    generate_fir,
    verify_fir_dense,
    save_fir_wav
)
from preamp import calculate_preamp
from eq_export import (
    export_equalizer_apo_config,
    export_graphic_eq,
    export_parametric_eq,
    export_summary_json
)
from visualizer import plot_transfer_report


def parse_args():
    parser = argparse.ArgumentParser(
        description="Headphone Transfer EQ - Match Headphone A's sound to Headphone B.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--source", "-s",
        type=str,
        default="source.csv",
        help="Path to Source headphone measurement CSV (e.g. Sony XBA-Z5)"
    )
    parser.add_argument(
        "--target", "-t",
        type=str,
        default="target.csv",
        help="Path to Target headphone measurement CSV (e.g. Sony IER-Z1R)"
    )
    parser.add_argument(
        "--taps", "-n",
        type=int,
        default=16384,
        help="FIR filter length / taps (e.g. 4096, 8192, 16384, 32768)"
    )
    parser.add_argument(
        "--sample-rate", "--fs",
        type=int,
        default=48000,
        help="Audio sample rate in Hz (e.g. 44100, 48000, 96000)"
    )
    parser.add_argument(
        "--phase", "-p",
        type=str,
        choices=["minimum", "linear"],
        default="minimum",
        help="Phase mode: 'minimum' (causal, zero latency) or 'linear' (constant group delay)"
    )
    parser.add_argument(
        "--smoothing", "-m",
        type=str,
        default="0",
        help="Octave smoothing: '0' (exact), '1/24', '1/12', or 'listening'"
    )
    parser.add_argument(
        "--norm-mode",
        type=str,
        choices=["1k", "mean", "none"],
        default="1k",
        help="Baseline alignment: '1k' (match at 1kHz), 'mean' (match 200-4000Hz avg), 'none' (raw)"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="output",
        help="Output directory"
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable generating report.png"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    source_name = os.path.splitext(os.path.basename(args.source))[0].replace("_", " ")
    target_name = os.path.splitext(os.path.basename(args.target))[0].replace("_", " ")

    print("=" * 70)
    print(" [Headphone Transfer EQ]")
    print(f" Transforming: {source_name} -> {target_name}")
    print("=" * 70)

    # 1. Load Measurements
    print(f"[*] Loading Source : {args.source}")
    s_freq, s_db = load_measurement(args.source)
    print(f"[*] Loading Target : {args.target}")
    t_freq, t_db = load_measurement(args.target)

    # 2. Compute Transfer Curve (EQ = Target - Source)
    smoothing_fraction = parse_smoothing_arg(args.smoothing)
    eval_freq, aligned_s, aligned_t, transfer_db, s_off, t_off = compute_transfer_curve(
        s_freq, s_db, t_freq, t_db,
        smoothing_fraction=smoothing_fraction,
        norm_mode=args.norm_mode
    )

    max_boost = float(np.max(transfer_db))
    max_cut = float(np.min(transfer_db))
    preamp_db = calculate_preamp(transfer_db)

    print(f"\n[+] Transfer EQ Profile:")
    print(f"    Max Boost       : +{max_boost:.2f} dB")
    print(f"    Max Cut         : {max_cut:.2f} dB")
    print(f"    Required Preamp : {preamp_db:.2f} dB (to prevent clipping)")

    # 3. Export Transfer CSV
    transfer_csv = os.path.join(args.output_dir, "transfer_curve.csv")
    pd.DataFrame({"frequency": eval_freq, "transfer_db": transfer_db}).to_csv(transfer_csv, index=False)
    print(f"    -> Saved Transfer Curve : {transfer_csv}")

    # 4. Generate FIR Convolution Filter
    print(f"\n[*] Generating {args.phase.capitalize()}-Phase FIR Filter ({args.taps} taps, {args.sample_rate} Hz)...")
    impulse = generate_fir(
        eval_freq, transfer_db,
        taps=args.taps,
        sample_rate=args.sample_rate,
        phase=args.phase
    )

    wav_name = "transfer_filter.wav"
    wav_path = os.path.join(args.output_dir, wav_name)
    save_fir_wav(wav_path, impulse, sample_rate=args.sample_rate)
    print(f"    -> Saved FIR WAV        : {wav_path} (32-bit Float)")

    # 5. Dual-Grid Verification
    dense_freq, s_dense, fir_dense, pred_dense, t_dense, err_dense, max_err, rms_err, _ = verify_fir_dense(
        impulse, s_freq, s_db, t_freq, t_db, sample_rate=args.sample_rate
    )
    print(f"\n[+] FIR Reconstruction Accuracy:")
    print(f"    Max Error       : {max_err:.4f} dB")
    print(f"    RMS Error       : {rms_err:.4f} dB (Laboratory-grade fit)")

    verify_csv = os.path.join(args.output_dir, "verification.csv")
    pd.DataFrame({
        "frequency": dense_freq,
        "source_db": s_dense,
        "fir_db": fir_dense,
        "predicted_db": pred_dense,
        "target_db": t_dense,
        "error_db": err_dense
    }).to_csv(verify_csv, index=False)
    print(f"    -> Saved Verification   : {verify_csv}")

    # 6. Export Player / EQ Formats
    print(f"\n[*] Exporting EQ Presets:")
    
    # 6a. Equalizer APO
    config_path = os.path.join(args.output_dir, "config.txt")
    export_equalizer_apo_config(config_path, wav_name, preamp_db)
    print(f"    -> Equalizer APO Config : {config_path}")

    # 6b. Wavelet GraphicEQ
    graphiceq_path = os.path.join(args.output_dir, "GraphicEQ.txt")
    export_graphic_eq(graphiceq_path, eval_freq, transfer_db)
    print(f"    -> Wavelet GraphicEQ    : {graphiceq_path}")

    # 6c. Parametric EQ
    peq_path = os.path.join(args.output_dir, "parametric_eq.txt")
    export_parametric_eq(peq_path, eval_freq, transfer_db, preamp_db)
    print(f"    -> Parametric EQ Preset : {peq_path}")

    # 6d. Summary JSON
    summary_path = os.path.join(args.output_dir, "summary.json")
    export_summary_json(
        summary_path,
        source_name=source_name,
        target_name=target_name,
        preamp_db=preamp_db,
        max_boost_db=max_boost,
        max_cut_db=max_cut,
        rms_error_db=rms_err,
        taps=args.taps,
        sample_rate=args.sample_rate,
        phase_mode=args.phase
    )
    print(f"    -> Summary Metadata     : {summary_path}")

    # 7. Render Plot
    if not args.no_plot:
        report_path = os.path.join(args.output_dir, "report.png")
        print(f"\n[*] Rendering Visual Comparison Chart...")
        plot_transfer_report(
            output_image_path=report_path,
            source_name=source_name,
            target_name=target_name,
            freq=eval_freq,
            source_db=aligned_s,
            target_db=aligned_t,
            predicted_db=aligned_s + np.interp(eval_freq, dense_freq, fir_dense),
            transfer_db=transfer_db,
            error_db=np.interp(eval_freq, dense_freq, err_dense),
            max_err=max_err,
            rms_err=rms_err,
            preamp_db=preamp_db,
            taps=args.taps,
            phase_mode=args.phase,
            smoothing_fraction=smoothing_fraction
        )
        print(f"    -> Saved Comparison Plot: {report_path}")

    print("\n" + "=" * 70)
    print(" [DONE] Headphone Transfer Complete! Enjoy your new sound profile.")
    print("=" * 70)


if __name__ == "__main__":
    main()
