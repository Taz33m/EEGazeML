"""Run one paired experiment and save inspectable, non-executable results."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_processing.synthetic_generator import EFFECTS
from src.experiment import DEFAULT_SEED, DEFAULT_SUBJECTS, run_experiment
from src.models.classifier import MentalStateClassifier


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--subjects", type=int, help=f"Simulated subjects (default {DEFAULT_SUBJECTS})"
    )
    parser.add_argument(
        "--effect",
        choices=EFFECTS,
        help="Simulated condition contrast (default standard)",
    )
    parser.add_argument(
        "--model-type", choices=MentalStateClassifier.MODEL_TYPES, default="logistic"
    )
    parser.add_argument(
        "--edf-dir", type=Path, help="Directory of local paired EDF files"
    )
    parser.add_argument(
        "--edf-layout",
        choices=["eegmat", "legacy-synthetic"],
        help="Which condition is _1? eegmat = baseline, legacy-synthetic = arithmetic",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Accepted for compatibility. Always trains.",
    )
    args = parser.parse_args(argv)
    if (args.edf_dir is None) != (args.edf_layout is None):
        parser.error("Use --edf-dir and --edf-layout together.")
    if args.edf_dir and (args.subjects is not None or args.effect is not None):
        parser.error("--subjects and --effect apply only to simulated signals.")
    if not 0 <= args.seed < 2**32:
        parser.error("Choose a seed between 0 and 4294967295.")
    try:
        experiment = run_experiment(
            seed=args.seed,
            subjects=args.subjects if args.subjects is not None else DEFAULT_SUBJECTS,
            effect=args.effect or "standard",
            model_type=args.model_type,
            edf_dir=args.edf_dir,
            layout=args.edf_layout,
            retain_signals=False,
        )
        experiment.save(args.output)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    report = experiment.report
    print(
        f"{report['source']} · {report['effect'] or report['layout']} · "
        f"{report['model_type']} · seed {report['seed']}"
    )
    print(
        f"Subjects: {len(report['train_subjects'])} train / {len(report['test_subjects'])} test"
    )
    print(
        f"Held-out accuracy {report['metrics']['accuracy']:.1%}  "
        f"Majority baseline {report['baseline_metrics']['accuracy']:.1%}  "
        f"Macro F1 {report['metrics']['macro_f1']:.3f}"
    )
    if args.edf_dir is None:
        print(
            "Simulated recordings only. These results cannot establish performance on people."
        )
    print(f"Wrote {args.output / 'report.json'} and {args.output / 'predictions.csv'}")


if __name__ == "__main__":
    main()
