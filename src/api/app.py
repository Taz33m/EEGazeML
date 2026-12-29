"""Portable EEGMat study and a separate local synthetic signal API."""

import argparse
import base64
import hashlib
import os
import sys
from functools import lru_cache
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flask import Flask, Response, abort, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from src.build_site import FILM, reader
from src.data_processing.synthetic_generator import CONDITIONS, EFFECTS
from src.experiment import run_experiment
from src.feature_extraction.brainwave_features import band_powers, spectrum

STATIC = Path(__file__).resolve().parents[1] / "dashboard" / "static"
app = Flask(__name__, static_folder=str(STATIC), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 1024
app.json.sort_keys = False


@lru_cache(maxsize=len(EFFECTS))
def _demo(effect):
    return run_experiment(effect=effect)


def experiment():
    effect = request.args.get("effect", "standard")
    if (
        effect not in EFFECTS
        or set(request.args) - {"effect"}
        or len(request.args.getlist("effect")) > 1
    ):
        abort(400, "Choose a single effect: none, standard or strong.")
    return _demo(effect)


@app.after_request
def local_assets(response):
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; object-src 'none'",
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.errorhandler(HTTPException)
def client_error(error):
    return jsonify(error=error.description), error.code


@lru_cache(maxsize=1)
def portable_page():
    html = reader()

    def digest(tag):
        content = html.split("<" + tag + ">", 1)[1].split("</" + tag + ">", 1)[0]
        value = base64.b64encode(hashlib.sha256(content.encode()).digest()).decode()
        return f"'sha256-{value}'"

    csp = (
        "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; img-src data:; "
        f"script-src {digest('script')}; style-src {digest('style')}"
    )
    return html, csp


@app.get("/")
@app.get("/index.html")
def study():
    html, csp = portable_page()
    return Response(
        html, mimetype="text/html", headers={"Content-Security-Policy": csp}
    )


@app.get("/film/", defaults={"asset": "index.html"})
@app.get("/film/<asset>")
def film(asset):
    mimetype = "text/vtt" if asset.endswith(".vtt") else None
    return send_from_directory(FILM, asset, mimetype=mimetype)


@app.get("/simulator/")
def dashboard():
    return app.send_static_file("index.html")


@app.get("/health")
def health():
    return {"status": "ok", "source": "synthetic"}


@app.get("/model-info")
def model_info():
    return experiment().report


@app.post("/predict")
def predict():
    """Look up a held-out prediction. No uploads, user features or model files."""
    if request.mimetype != "application/json":
        abort(415, "This demo accepts a JSON subject_id and condition only.")
    body = request.get_json()
    if (
        not isinstance(body, dict)
        or set(body) != {"subject_id", "condition"}
        or not isinstance(body["subject_id"], str)
        or body["condition"] not in CONDITIONS
    ):
        abort(
            400,
            'Use {"subject_id":"04","condition":"baseline"} or condition "arithmetic".',
        )
    for row in experiment().report["predictions"]:
        if (
            row["subject_id"] == body["subject_id"]
            and row["condition"] == body["condition"]
        ):
            return {"source": "synthetic", **row}
    abort(404, "Select a simulated subject from test_subjects in /model-info.")


@app.get("/signals/<subject_id>")
def signals(subject_id):
    demo = experiment()
    if subject_id not in demo.signals:
        abort(404, "Unknown held-out subject.")
    data = {}
    for condition, values in demo.signals[subject_id].items():
        frequencies, density = spectrum(values, demo.report["sample_rate_hz"])
        valid = (frequencies >= 0.5) & (frequencies < 45)
        data[condition] = {
            "band_power": {
                name: power.tolist()
                for name, power in band_powers(frequencies, density).items()
            },
            "traces_uv": (values * 1e6).round(3).tolist(),
            "mean_psd": density[:, valid].mean(axis=0).tolist(),
        }
    return {
        "source": "synthetic",
        "subject_id": subject_id,
        "frequencies": frequencies[valid].tolist(),
        "recordings": data,
    }


@app.get("/predictions.csv")
def download_csv():
    return Response(
        experiment().predictions_csv(),
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=synthetic-predictions.csv"
        },
    )


@app.get("/report.json")
def download_report():
    return Response(
        experiment().report_json(),
        mimetype="application/json",
        headers={"Content-Disposition": "attachment; filename=synthetic-report.json"},
    )


def main(default_port=4230):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port", type=int, default=os.environ.get("PORT", default_port)
    )
    app.run(host="127.0.0.1", port=parser.parse_args().port, debug=False)


if __name__ == "__main__":
    main(default_port=5000)
