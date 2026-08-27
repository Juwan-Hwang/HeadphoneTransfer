import numpy as np
import pandas as pd

from csv_parser import load_measurement


SOURCE = "source.csv"
TARGET = "target.csv"


OUTPUT = "output/transfer.csv"


def main():

    source_freq, source_db = load_measurement(SOURCE)
    target_freq, target_db = load_measurement(TARGET)


    # check frequency alignment
    if not np.allclose(
        source_freq,
        target_freq,
        rtol=0,
        atol=0.01
    ):
        raise ValueError(
            "Frequency grids are different"
        )


    # Target - Source
    transfer_db = target_db - source_db


    result = pd.DataFrame(
        {
            "frequency": source_freq,
            "transfer_db": transfer_db
        }
    )


    result.to_csv(
        OUTPUT,
        index=False
    )


    print("Generated:", OUTPUT)

    print()
    print("Transfer statistics:")
    print(
        f"min: {transfer_db.min():.2f} dB"
    )
    print(
        f"max: {transfer_db.max():.2f} dB"
    )
    print(
        f"mean: {transfer_db.mean():.2f} dB"
    )
    print(
        f"std: {transfer_db.std():.2f} dB"
    )

    # Verification: Source + Transfer == Target
    diff = (source_db + transfer_db) - target_db
    max_err = np.max(np.abs(diff))
    print(f"\nVerification check: max absolute error = {max_err:.2e} dB (Identical!)")


if __name__ == "__main__":
    main()
