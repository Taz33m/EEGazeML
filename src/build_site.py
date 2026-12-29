"""Assemble a portable study reader and an optional static simulation lab."""

import argparse
import base64
import gzip
import json
import shutil
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILM = ROOT / "film"
READER = ROOT / "src/reader"


def reader():
    """The single HTML file works directly from disk, without a Python server."""
    dataset = ROOT / "study"
    report = (dataset / "report.json").read_text(encoding="utf-8")
    study = json.loads(report)
    previews = gzip.decompress((dataset / "traces.bin.gz").read_bytes())
    version, rows, channels, rate, samples, units = struct.unpack_from("<6H", previews)
    if (
        (version, rows, channels, rate, samples, units) != (1, 72, 19, 125, 1000, 10)
        or len(study["predictions"]) != rows
        or len(study["channels"]) != channels
        or len(previews) != 12 + rows * channels * samples * 2
    ):
        raise ValueError("Expected 72 matching 19-channel display previews.")
    for i, row in enumerate(study["predictions"]):
        if (row["subject_id"], row["condition"]) != (
            f"{i // 2:02d}",
            ("baseline", "arithmetic")[i % 2],
        ):
            raise ValueError("Preview order and report order differ.")
    comparison = json.loads((dataset / "comparison.json").read_text(encoding="utf-8"))
    if comparison["records"] != [
        [r["subject_id"], r["condition"]] for r in study["predictions"]
    ]:
        raise ValueError("The study and model comparison use different recordings.")
    spatial = json.loads((dataset / "covariance.json").read_text(encoding="utf-8"))
    if spatial["channels"] != study["channels"]:
        raise ValueError("The covariance and study channels differ.")
    comparison["triangles"] = spatial["minute_covariances"]
    timing = json.loads((dataset / "timing.json").read_text(encoding="utf-8"))
    comparison["timing"] = {
        key: [r["margin"] for r in task["predictions"]]
        for key, task in timing["tasks"].items()
    }
    comparison["replication"] = json.loads(
        (ROOT / "experiments/shin/results.json").read_text(encoding="utf-8")
    )
    comparison = json.dumps(comparison, separators=(",", ":"), allow_nan=False)
    template = (READER / "index.html").read_text(encoding="utf-8")
    for tag, text in [
        ("COMPARE", (READER / "compare.html").read_text(encoding="utf-8")),
        ("MODELS", comparison.replace("<", r"\u003c")),
        (
            "STYLE",
            "\n".join(
                (READER / name).read_text(encoding="utf-8")
                for name in ("reader.css", "compare.css")
            ),
        ),
        (
            "SCRIPT",
            "\n".join(
                (READER / name).read_text(encoding="utf-8")
                for name in ("compare.js", "reader.js")
            ),
        ),
        ("SAMPLES", base64.b64encode(previews).decode("ascii")),
        ("DATA", report.replace("<", r"\u003c")),
    ]:
        template = template.replace("<!--" + tag + "-->", text)
    return template


def _export(client, effect, folder, endpoint, name):
    with client.get(endpoint, query_string={"effect": effect}) as response:
        if response.status_code != 200:
            raise ValueError(f"Could not export {endpoint}")
        (folder / name).write_bytes(response.data)
        return response.get_json(silent=True)


def simulation(dest):
    """Freeze the local Flask demo through the same endpoints as the browser."""
    from src.api.app import STATIC, app
    from src.data_processing.synthetic_generator import EFFECTS

    dest.mkdir(parents=True, exist_ok=True)
    for asset in ("mark.svg", "style.css", "dashboard.js", "plots.js"):
        (dest / asset).write_bytes((STATIC / asset).read_bytes())
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    html = html.replace('"/static/', '"./').replace(
        "<body>", '<body data-static="true">'
    )
    (dest / "index.html").write_text(html, encoding="utf-8")
    with app.test_client() as client:
        for effect in EFFECTS:
            folder = dest / effect
            folder.mkdir(exist_ok=True)

            report = _export(client, effect, folder, "/report.json", "report.json")
            if report["source"] != "synthetic":
                raise ValueError("Simulator must contain generated data only.")
            _export(client, effect, folder, "/predictions.csv", "predictions.csv")
            for subject in report["test_subjects"]:
                _export(
                    client, effect, folder, f"/signals/{subject}", subject + ".json"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    parser.add_argument(
        "--reader-only",
        action="store_true",
        help="Only write the self-contained study.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    index = args.output / "index.html"
    index.write_text(reader(), encoding="utf-8")
    print(f"Portable study written to {index}")
    if not args.reader_only:
        shutil.copytree(FILM, args.output / "film", dirs_exist_ok=True)
        simulation(args.output / "simulator")


if __name__ == "__main__":
    main()
