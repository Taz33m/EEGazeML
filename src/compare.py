"""Same-person, same-recording comparisons for the published EEGMat study."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "study"
NAMES = {
    "original": "Five bands",
    "electrode": "Electrode power",
    "shape": "Spectral shape",
    "mdm": "Covariance",
    "cbramod": "CBraMod",
    "vote": "Three votes",
}
VOTERS = ("electrode", "mdm", "cbramod")
LABELS = ("baseline", "arithmetic")
SUBJECTS = 36
SEED = 42
SWAPS = 999
TARGET = np.tile([0, 1], SUBJECTS)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_order(rows):
    if len(rows) != len(TARGET):
        raise ValueError(
            "Expected exactly two EEGMat recordings from each of 36 subjects."
        )
    for i, row in enumerate(rows):
        if row["subject_id"] != f"{i // 2:02d}" or row["condition"] != LABELS[i % 2]:
            raise ValueError(f"Expected canonical EEGMat order at row {i + 1}.")


def features(study, *, shape=False):
    """Both transforms use data from an individual recording only."""
    check_order(study["predictions"])
    powers = np.array(
        [
            [row["band_power"][b] for b in study["feature_names"]]
            for row in study["predictions"]
        ]
    )
    if (
        powers.shape != (72, 5, 19)
        or not np.isfinite(powers).all()
        or np.any(powers <= 0)
    ):
        raise ValueError(
            "Expected 19 positive electrode measurements per recording and band."
        )
    x = np.log10(powers)
    if shape:
        x -= x.mean(axis=1, keepdims=True)
    return x.reshape(len(TARGET), -1)


def splits(x):
    for k in range(0, len(x), 2):
        test = slice(k, k + 2)
        train = np.arange(len(x)) // 2 != k // 2
        scaler = StandardScaler().fit(x[train])
        yield train, test, scaler.transform(x[train]), scaler.transform(x[test])


def electrode_model(x):
    """One fitted weight vector per held-out pair, in band × electrode order."""
    margins = np.empty(len(TARGET))
    terms = np.empty_like(x)
    bias = np.empty(len(TARGET))
    for train, test, x_train, x_test in splits(x):
        model = LogisticRegression(C=1.0).fit(x_train, TARGET[train])
        terms[test] = x_test * model.coef_[0]
        bias[test] = model.intercept_[0]
        margins[test] = model.decision_function(x_test)
    np.testing.assert_allclose(margins, bias + terms.sum(axis=1), atol=1e-10)
    return margins, terms, bias


def assignments(repeats):
    swaps = np.random.default_rng(SEED).integers(2, size=(repeats, SUBJECTS))
    return np.repeat(swaps, 2, axis=1) ^ TARGET


def negative_control(x, repeats=SWAPS):
    """Refit for every label swap. Train-only scaling is independent of labels."""
    labels = assignments(repeats)
    hits = np.zeros(repeats, dtype=int)
    for train, test, x_train, x_test in splits(x):
        for i, y in enumerate(labels):
            model = LogisticRegression(C=1.0).fit(x_train, y[train])
            hits[i] += np.count_nonzero(model.predict(x_test) == y[test])
    return hits


def load_margins(rows):
    check_order(rows)
    values = np.array([r["margin"] for r in rows])
    if values.shape != TARGET.shape or not np.isfinite(values).all():
        raise ValueError("Each recording requires one finite margin.")
    for row, margin in zip(rows, values, strict=True):
        if row["prediction"] != LABELS[int(margin > 0)]:
            raise ValueError(f"Margin contradicts prediction for {row['subject_id']}.")
    return values


def summary(margins, base):
    decisions = (margins > 0).astype(int)
    hits = decisions == TARGET
    gain = hits.astype(int) - base.astype(int)
    tn, fp, fn, tp = np.bincount(2 * TARGET + decisions, minlength=4).tolist()
    by_person = gain.reshape(-1, 2).mean(axis=1)
    draws = np.random.default_rng(SEED).choice(by_person, size=(10_000, SUBJECTS))
    return {
        "correct": int(hits.sum()),
        "accuracy": float(hits.mean()),
        "macro_f1": tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn),
        "matrix": [[tn, fp], [fn, tp]],
        "both": int(hits.reshape(-1, 2).all(axis=1).sum()),
        "fixed": int((gain == 1).sum()),
        "lost": int((gain == -1).sum()),
        "delta": float(by_person.mean()),
        "interval": np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist(),
    }


def baseline(study):
    rows = study["predictions"]
    check_order(rows)
    logits = np.array(
        [
            study["folds"][r["subject_id"]]["intercept"]
            + sum(r["contributions"].values())
            for r in rows
        ]
    )
    for r, margin in zip(rows, logits, strict=True):
        if r["prediction"] != LABELS[int(margin > 0)]:
            raise ValueError("Baseline decisions do not match the original report.")
    return logits


EXPLORATORY = {
    "diagonal": "Diagonal only",
    "spectrum": "Eigenvalues only",
    "scale": "Total scale only",
    "normalized": "Unit trace",
}


def perturbations(matrices):
    """Post-hoc sensitivity checks. Every transform is per recording."""
    diagonal = np.eye(19) * matrices.diagonal(axis1=-2, axis2=-1)[..., None, :]
    spectrum = np.eye(19) * np.linalg.eigvalsh(matrices)[..., None, :]
    scale = matrices.trace(axis1=-2, axis2=-1)[..., None, None]
    return {
        "diagonal": diagonal,
        "spectrum": spectrum,
        "scale": scale,
        "normalized": matrices / scale,
    }


def ablate(matrices):
    from src.covariance import class_means, distance

    for key, x in perturbations(matrices).items():
        margins = []
        for i, pair in enumerate(x):
            rest, task = class_means(x, i)
            for minute in pair:
                margins.append(distance(minute, rest) - distance(minute, task))
        yield key, np.array(margins)


def voting(margins):
    """An odd vote on each row. An exact zero margin votes for baseline."""
    return sum(np.where(margins[key] > 0, 1, -1) for key in VOTERS)


def evaluate(study, spatial):
    """Re-fit from the checked-in measurements without EDF files or PyTorch."""
    from experiments.cbramod.head import replay as frozen_replay
    from src import covariance

    if list(study["channels"]) != list(covariance.CHANNELS) or study["labels"] != list(
        LABELS
    ):
        raise ValueError("The studies must use the same channel order and labels.")
    mdm = covariance.replay(spatial)
    margins = {"original": baseline(study)}
    evidence = {}
    for key in ("electrode", "shape"):
        x = features(study, shape=key == "shape")
        margins[key], terms, bias = electrode_model(x)
        evidence[key] = {
            "intercepts": bias.tolist(),
            "terms": terms.reshape(-1, 5, 19).round(10).tolist(),
        }
    margins["mdm"] = load_margins(mdm)
    margins["cbramod"] = load_margins(frozen_replay())
    margins["vote"] = voting(margins)
    evidence["mdm"] = {
        "distances": [[r["distance_baseline"], r["distance_arithmetic"]] for r in mdm]
    }
    margins.update(ablate(covariance.unpack(spatial["minute_covariances"])))
    original = (margins["original"] > 0) == TARGET
    models = {}
    for key, name in (NAMES | EXPLORATORY).items():
        models[key] = {
            "name": name,
            "exploratory": key in EXPLORATORY,
            "margins": margins[key].tolist(),
            **summary(margins[key], original),
            **evidence.get(key, {}),
        }
    return {
        "attribution": study["attribution"],
        "records": [[r["subject_id"], r["condition"]] for r in study["predictions"]],
        "models": models,
    }


def control_summary(counts, observed):
    if len(counts) != SWAPS or any(
        type(n) is not int or not 0 <= n <= 72 for n in counts
    ):
        raise ValueError("Invalid recording counts for within-person label swaps.")
    return {
        "seed": SEED,
        "runs": len(counts),
        "correct": counts,
        "mean": sum(counts) / (72 * len(counts)),
        "at_least_observed": sum(n >= observed for n in counts),
    }


def verify(report, saved):
    if (
        report["records"] != saved["records"]
        or report["models"].keys() != saved["models"].keys()
    ):
        raise ValueError("The comparison models or recording order changed.")
    for key, model in report["models"].items():
        old = saved["models"][key]
        if old.keys() != model.keys():
            raise ValueError(f"Fields changed in {key}.")
        for field, value in model.items():
            if field in {"margins", "distances", "terms", "intercepts"}:
                np.testing.assert_allclose(
                    value, old[field], atol=1e-5, rtol=1e-5, err_msg=key
                )
            elif value != old[field]:
                raise ValueError(f"{key} mismatched {field}")
        if not np.array_equal(
            np.array(old["margins"]) > 0, np.array(model["margins"]) > 0
        ):
            raise ValueError(f"{key} changed a decision.")
    control = control_summary(
        saved["control"]["correct"], report["models"]["electrode"]["correct"]
    )
    if control != saved["control"]:
        raise ValueError("Label swap summary does not match the saved runs.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="Re-run the 999 label swaps and write a new JSON file. Otherwise verify the bundled results.",
    )
    options = parser.parse_args(argv)
    if options.output and options.output.exists():
        parser.error("Choose a new output file.")
    study = read(STUDY / "report.json")
    result = evaluate(study, read(STUDY / "covariance.json"))
    print(
        "Method                 Correct  Both   Fixed   Lost   Accuracy   Δ points [95% interval]"
    )
    for key, model in result["models"].items():
        if key == "diagonal":
            print("Exploratory covariance checks")
        lo, hi = model["interval"]
        print(
            f"{model['name']:22} {model['correct']:>2}/72   {model['both']:>3}   {model['fixed']:>5}  {model['lost']:>5}     "
            f"{model['accuracy']:>6.1%}   {100 * model['delta']:+5.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
        )
    if options.output:
        hits = negative_control(features(study))
        result["control"] = control_summary(
            hits.tolist(), result["models"]["electrode"]["correct"]
        )
        options.output.parent.mkdir(parents=True, exist_ok=True)
        with options.output.open("x", encoding="utf-8") as dest:
            json.dump(result, dest, allow_nan=False, separators=(",", ":"))
            dest.write("\n")
    else:
        saved = read(STUDY / "comparison.json")
        verify(result, saved)
        result["control"] = saved["control"]
        print("Re-fitted all classifiers and checked saved control counts.")
    control = result["control"]
    print(
        f"Electrode power label swaps: {control['at_least_observed']} of {SWAPS} reached the observed accuracy."
    )


if __name__ == "__main__":
    main()
