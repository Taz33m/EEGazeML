"""Export paired simulated EDF files in EEGMat order for local testing."""

import argparse
from pathlib import Path

from src.data_processing.synthetic_generator import SyntheticEEGGenerator

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("data/synthetic_eeg_expanded")
    )
    parser.add_argument("--subjects", type=int, default=30)
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generator = SyntheticEEGGenerator(sfreq=500, random_state=args.seed)
    generator.generate_dataset(
        args.output, n_subjects=args.subjects, duration=args.duration
    )
    print(
        f"Wrote {2 * args.subjects} synthetic EDF files to {args.output} (layout eegmat)"
    )
