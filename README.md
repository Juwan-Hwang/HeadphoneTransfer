# 🎧 HeadphoneTransfer

> **High-Precision Headphone Frequency Response Transfer Engine & FIR Filter Compiler**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)

---

## 💡 Why HeadphoneTransfer?

Traditional equalizer utilities such as **AutoEq** are primarily designed as **Target Optimizers**:
$$\text{Headphone A} \longrightarrow \text{Generalized Target (Harman, Diffuse-Field, Free-Field)}$$

However, audiophiles, sound engineers, and researchers frequently encounter a more direct problem:
$$\text{"How can I make my current Headphone A sound as close as possible to Headphone B?"}$$

For example:
- **Sony XBA-Z5** $\longrightarrow$ **Sony IER-Z1R**
- **Sennheiser HD600** $\longrightarrow$ **Sennheiser HD650**
- **Beyerdynamic Xelento** $\longrightarrow$ **Sennheiser IE900**

**HeadphoneTransfer** provides an end-to-end, measurement-driven DSP pipeline that compiles any pair of acoustic measurements into bit-perfect FIR convolution filters, Wavelet GraphicEQ presets, and Equalizer APO configurations.

---

## 📐 1. Mathematical Foundations & DSP Architecture

```
[ Measurement Inputs ]
 Source CSV (A)  +  Target CSV (B)
        │
        ▼
[ Baseline Normalization ]
 Reference Alignment (1 kHz / Speech-band Mean / Raw)
 Logarithmic Frequency Grid Mapping (65,536 FFT Bins)
 Optional Fractional-Octave Gaussian Regularization
        │
        ▼
[ FIR Synthesis Engine ]
 ├── Minimum-Phase (Discrete Symmetric Real-Cepstrum Decomposition)
 └── Linear-Phase (Constant Group Delay with Tukey Tapering)
        │
        ▼
[ Dual-Grid Numerical Verification ]
 ├── Sparse Grid (Original Measurement Nodes)
 └── Dense Grid (65,536 Continuous Bins, 20 Hz ~ 20 kHz)
        │
        ▼
[ Multi-Format DSP Exporters ]
 ├── Equalizer APO (32-bit Float WAV + config.txt + Dynamic Preamp)
 ├── Wavelet for Android (GraphicEQ.txt)
 ├── Parametric EQ (10-Band Peaking Presets)
 ├── Metadata Manifest (SHA-256 Provenance & Parameters)
 └── Standalone Archive (.htfc Package)
```

### 1.1 Transfer Function Formulation
Given the frequency response of the source headphone $H_{\text{Source}}(f)$ and target headphone $H_{\text{Target}}(f)$:

$$H_{\text{FIR}}(f) = \frac{H_{\text{Target}}(f)}{H_{\text{Source}}(f)} \quad \Longleftrightarrow \quad \text{EQ}_{\text{dB}}(f) = \text{Target}_{\text{dB}}(f) - \text{Source}_{\text{dB}}(f)$$

### 1.2 Discrete Symmetric Real-Cepstrum Minimum-Phase Liftering
To guarantee a strictly causal filter with minimum group delay and zero pre-ringing:
1. Construct the complete conjugate-symmetric log-magnitude spectrum of length $N = 65536$:
   $$L[k] = \ln \left| H_{\text{FIR}}(k) \right|, \quad k = 0, 1, \dots, N-1$$
2. Compute the real cepstrum via inverse discrete Fourier transform:
   $$c[n] = \mathcal{F}^{-1}\{L[k]\}[n] = \frac{1}{N} \sum_{k=0}^{N-1} L[k] e^{j \frac{2\pi}{N} k n}$$
3. Apply the causal liftering window:
   $$c_{\text{min}}[n] = \begin{cases} c[0], & n = 0 \\ 2 c[n], & 1 \le n < N/2 \\ c[N/2], & n = N/2 \\ 0, & N/2 < n < N \end{cases}$$
4. Forward FFT yields the complex analytic spectrum $H_{\text{min}}[k] = \exp\left(\mathcal{F}\{c_{\text{min}}[n]\}[k]\right)$.
5. Time-domain IFFT produces the causal minimum-phase impulse response $h[n]$, truncated to the specified filter length (e.g. $M = 16384$ taps).

> **Rigorous Clarification on Truncated FIR**: The theoretical $N$-point spectrum is mathematically exact, but truncating $h[n]$ to $M = 16384$ taps represents the real-world operational discrete filter. The measured **RMS error of $0.0086\text{ dB}$** reflects the true performance of the deployed 16,384-tap FIR filter across the audible spectrum.

### 1.3 Linear-Phase Mode
- **Constant Group Delay**: $\tau_g = \frac{M - 1}{2 f_s} \approx 170.7\text{ ms}$ (@ 16384 taps, $48\text{ kHz}$).
- **Zero Phase Dispersion**: Preserves absolute waveform envelopes across all harmonics, using a symmetric Tukey window ($\alpha = 0.05$) to suppress Gibbs truncation ripple.

---

## 📊 2. Dual-Grid Numerical Verification (Sony XBA-Z5 ➔ IER-Z1R)

The system performs simultaneous verification against both the original measurement nodes and a continuous 65,536-point logarithmic grid:

| Verification Grid | Number of Bins | Max Absolute Error | RMS Error | Accuracy Conclusion |
| :--- | :--- | :--- | :--- | :--- |
| **Sparse Grid** | 695 nodes | **0.0602 dB** | **0.0077 dB** | Exact alignment on measurement nodes |
| **Dense Grid** | 65,536 bins (20Hz - 20kHz) | **0.0653 dB** | **0.0086 dB** | Continuous interpolation with zero ripple |

### Band-Segmented Residual Breakdown:
- **Sub-Bass (20 Hz - 60 Hz)**: RMS `0.0172 dB` | Max `0.0653 dB`
- **Bass (60 Hz - 250 Hz)**: RMS `0.0068 dB` | Max `0.0237 dB`
- **Midrange (250 Hz - 5000 Hz)**: RMS `0.0054 dB` | Max `0.0113 dB`
- **Treble (5000 Hz - 10000 Hz)**: RMS `0.0054 dB` | Max `0.0081 dB`
- **Air (10000 Hz - 20000 Hz)**: RMS `0.0054 dB` | Max `0.0059 dB`

---

## 🔬 3. Quality & Validity Scoring (TDI & TVS)

### 3.1 Transfer Difficulty Index (TDI $\in [0.0, 1.0]$)
Quantifies the mechanical and acoustic compensation demand:
$$\text{TDI} = 0.40 \cdot \text{clip}\left(\frac{\max(|EQ|)}{20\text{dB}}, 0, 1\right) + 0.35 \cdot \text{clip}\left(\frac{\text{RMS}(EQ)}{10\text{dB}}, 0, 1\right) + 0.25 \cdot \text{clip}\left(\frac{\text{Roughness}(EQ)}{1.0}, 0, 1\right)$$
- `0.00 - 0.30`: **Easy** (Gentle correction, minimal distortion risk)
- `0.30 - 0.60`: **Moderate** (Standard multi-driver IEM transfer)
- `0.60 - 0.80`: **Hard** (Large boost/cut, significant headroom required)
- `0.80 - 1.00`: **Extreme** (Sharp high-Q resonance peaks)

### 3.2 Transfer Validity Score (TVS $\in [0.0, 1.0]$)
Evaluates whether the transfer is acoustically and mathematically credible, penalizing digital reconstruction errors, disparate measurement rigs, and driver excursion risks.

---

## 📈 4. Empirical Benchmark Suite (7 Flagship IEM Pairs)

Run `python benchmark.py` to evaluate cross-headphone transfers:

| Source Headphone | Target Headphone | Max Boost | Max Cut | Preamp | TDI | TVS | Dense RMS | 5k-10k Treble RMS |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Sony XBA-Z5** | **Sony IER-Z1R** | **+13.9 dB** | -6.7 dB | -13.9 dB | **0.662** | **1.000** | **0.0086 dB** | **0.0054 dB** |
| **Sennheiser IE900** | **Sony IER-Z1R** | **+14.2 dB** | -9.0 dB | -14.2 dB | **0.691** | **0.981** | **0.0877 dB** | **0.1637 dB** |
| **Beyer Xelento** | **Sennheiser IE900** | **+14.1 dB** | -8.6 dB | -14.1 dB | **0.722** | **0.848** | **0.3371 dB** | **0.0684 dB** |
| **JVC FW10000** | **Sony IER-Z1R** | **+10.4 dB** | -9.2 dB | -10.4 dB | **0.595** | **0.953** | **0.1435 dB** | **0.1192 dB** |
| **Xelento (Gen 1)** | **Xelento (Gen 2)** | **+7.7 dB** | -5.7 dB | -7.7 dB | **0.510** | **0.700** | **2.7481 dB** | **0.0711 dB** |

> 💡 **Benchmark Insight**: In the *Xelento 1 $\rightarrow$ Xelento 2* transfer, treble error (5k-10kHz) is minimal ($0.0711\text{ dB}$), while error is dominated by the sub-200Hz region. This demonstrates that **ear-tip seal, acoustic impedance, and rear-cavity damping variations exert a greater physical impact than high-frequency coupler variance**.

---

## 🔬 5. Engineering Status & Phase 5 Physical Closed-Loop Protocol

> 🏷️ **Current Project Status: Digital-Domain Validated, Acoustic-Domain Unverified**

```
┌────────────────────────────────────────────────────────┐
│ Experiment A: Baseline Physical Measurement            │
│ XBA-Z5 -> IEC 60318-4 (711) Coupler -> Z5_actual.csv   │
└────────────────────────────┬───────────────────────────┘
                             │
                             ▼
┌────────────────────────────────────────────────────────┐
│ Experiment B: In-Situ Equalized Physical Measurement   │
│ Player -> Equalizer APO (transfer_filter.wav) -> DAC   │
│ -> Amp -> XBA-Z5 -> 711 Coupler -> Z5_EQ.csv           │
└────────────────────────────┬───────────────────────────┘
                             │
                             ▼
┌────────────────────────────────────────────────────────┐
│ Experiment C: Closed-Loop Residual Evaluation          │
│ Residual(f) = Z5_EQ.csv - IER-Z1R.csv                  │
│ Physical Validation Targets:                           │
│   - Sub-bass & Bass (20 Hz - 200 Hz):   < 0.8 dB       │
│   - Midrange (200 Hz - 5 kHz):          < 0.5 dB       │
│   - Treble (5 kHz - 10 kHz):            < 1.5 - 2.0 dB │
└────────────────────────────────────────────────────────┘
```

---

## 🚀 6. Quick Start

### 6.1 Installation

```bash
git clone https://github.com/Juwan-Hwang/HeadphoneTransfer.git
cd HeadphoneTransfer
pip install -r requirements.txt
```

### 6.2 Running Transfer

```bash
# 1. Scientific mode (16384 Taps, 48kHz, Minimum Phase, 1kHz normalization)
python main.py --source source.csv --target target.csv

# 2. Listening mode with 1/24-octave Gaussian smoothing
python main.py --source source.csv --target target.csv --smoothing 1/24

# 3. Linear-phase mode (Constant group delay)
python main.py --source source.csv --target target.csv --phase linear

# 4. Run the benchmark suite across multiple IEMs
python benchmark.py
```

---

## 📦 7. Output Files (`output/`)

| File Name | Target Application | Description |
| :--- | :--- | :--- |
| **`transfer_filter.wav`** | Equalizer APO / Roon / HQPlayer | 32-bit Float FIR convolution impulse response (48kHz) |
| **`config.txt`** | Equalizer APO | Ready-to-use config with automatic safety Preamp (e.g. `-13.94 dB`) |
| **`GraphicEQ.txt`** | Wavelet (Android) / Equalizer APO | Wavelet-compatible GraphicEQ format |
| **`parametric_eq.txt`** | Poweramp / Peace EQ / Qudelix-5K | 10-Band parametric EQ reference gains |
| **`transfer_curve.csv`** | REW / Excel / Analysis | Discrete transfer response data |
| **`verification_dense.csv`** | Numerical Verification | 65,536-point continuous frequency error trace |
| **`metadata.json`** | Provenance Manifest | Immutable JSON with SHA-256 digests and DSP parameters |
| **`report.png`** | Image Viewer | 300 DPI high-resolution comparison chart |
| **`*.htfc`** | Interchange Archive | Standalone ZIP bundle containing all artifacts |

---

## 🎛️ 8. How to Use on Your Devices

### Method A: Windows (Equalizer APO)
1. Install [Equalizer APO](https://equalizerapo.com/).
2. Copy `output/transfer_filter.wav` and `output/config.txt` to the Equalizer APO `config/` directory (e.g. `C:\Program Files\EqualizerAPO\config\`).
3. Include `config.txt` in your Equalizer APO configuration.

### Method B: Android (Wavelet)
1. Transfer `output/GraphicEQ.txt` to your Android device.
2. Open Wavelet $\rightarrow$ AutoEq $\rightarrow$ select **Import** $\rightarrow$ choose `GraphicEQ.txt`.

### Method C: Portable DAC/Amps & Players (Qudelix-5K / Poweramp)
Refer to the gain values in `output/parametric_eq.txt` to manually configure PEQ filters.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE). Contributions, issues, and feature requests are welcome!
