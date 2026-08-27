import numpy as np
import pandas as pd
import soundfile as sf

from scipy.signal import freqz


SOURCE = "source.csv"
TARGET = "target.csv"
FIR = "output/transfer_filter.wav"


SAMPLE_RATE = 48000


def load_csv(path):

    df = pd.read_csv(path)

    return (
        df["frequency"].to_numpy(),
        df["raw"].to_numpy()
    )


def load_fir():

    impulse, sr = sf.read(FIR)

    if sr != SAMPLE_RATE:
        raise ValueError(
            f"Sample rate mismatch: {sr}"
        )

    return impulse


def main():

    source_freq, source_db = load_csv(SOURCE)
    target_freq, target_db = load_csv(TARGET)


    impulse = load_fir()


    # FIR frequency response

    w, h = freqz(
        impulse,
        worN=131072,
        fs=SAMPLE_RATE
    )


    fir_db = (
        20 *
        np.log10(
            np.maximum(
                np.abs(h),
                1e-12
            )
        )
    )


    # interpolate FIR response
    # onto measurement frequencies

    fir_at_measurement = np.interp(
        source_freq,
        w,
        fir_db
    )


    predicted = (
        source_db
        +
        fir_at_measurement
    )


    error = (
        predicted
        -
        target_db
    )


    print(
        "FIR verification"
    )

    print(
        f"Max error: {np.max(np.abs(error)):.4f} dB"
    )

    print(
        f"RMS error: {np.sqrt(np.mean(error**2)):.4f} dB"
    )


    result = pd.DataFrame(
        {
            "frequency": source_freq,
            "source": source_db,
            "fir": fir_at_measurement,
            "predicted": predicted,
            "target": target_db,
            "error": error
        }
    )


    result.to_csv(
        "output/fir_verify.csv",
        index=False
    )


if __name__ == "__main__":
    main()
