"""Local web dashboard for viewing sun heat maps.

Run with:  python -m suntrack.app
Then open http://127.0.0.1:5000
"""

from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
from flask import Flask, Response, jsonify, render_template, request

from .analyze import (
    analyze_day,
    analyzed_days,
    available_days,
    needs_analysis,
    save_analysis,
)
from .config import REPO_ROOT, load_config
from .maps import aggregate, render_overlay, to_png_bytes
from .roi import load_shapes, save_shapes

# templates/ lives at the project root, not inside the suntrack package.
app = Flask(__name__, template_folder=str(REPO_ROOT / "templates"))
CFG = load_config()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/days")
def api_days():
    return jsonify({
        "captured": available_days(CFG),
        "analyzed": analyzed_days(CFG),
    })


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """Analyze one day (or all pending) on demand from the UI."""
    day = (request.json or {}).get("day")
    force = bool((request.json or {}).get("force"))
    if day == "__all__":
        targets = [d for d in available_days(CFG) if force or needs_analysis(CFG, d)]
    else:
        targets = [day]
    done_list = []
    for d in targets:
        res = analyze_day(CFG, d)
        if res is not None:
            save_analysis(CFG, d, res)
            done_list.append(d)
    return jsonify({"analyzed": done_list})


def _selected_days() -> list[str]:
    raw = request.args.get("days", "")
    days = [d for d in raw.split(",") if d.strip()]
    # validate
    valid = []
    for d in days:
        try:
            dt.date.fromisoformat(d)
            valid.append(d)
        except ValueError:
            pass
    return valid


@app.route("/api/heatmap.png")
def api_heatmap():
    days = _selected_days()
    mode = request.args.get("mode", "average")
    alpha = float(request.args.get("alpha", 0.55))
    show_heat = request.args.get("heat", "1") != "0"
    show_shade = request.args.get("shade", "1") != "0"
    if not days:
        return Response("no days selected", status=400)
    result = aggregate(CFG, days, mode=mode)
    if result is None:
        return Response("no analysis for those days (analyze them first)", status=404)
    png = to_png_bytes(render_overlay(result, alpha=alpha,
                                      show_heat=show_heat, show_shade=show_shade))
    return Response(png, mimetype="image/png",
                    headers={"Cache-Control": "no-store"})


@app.route("/api/data")
def api_data():
    """Raw per-pixel grid so the browser can average sun inside a drawn circle.

    Binary layout (little-endian): int32 width, int32 height,
    then W*H float32 sun_fraction, W*H float32 confidence, W*H uint8 occluded.
    """
    days = _selected_days()
    mode = request.args.get("mode", "average")
    if not days:
        return Response("no days selected", status=400)
    result = aggregate(CFG, days, mode=mode)
    if result is None:
        return Response("no analysis for those days", status=404)
    h, w = result["sun_fraction"].shape[:2]
    outside = result.get("outside_roi")
    if outside is None:
        outside = np.zeros((h, w), dtype=bool)
    # unmeasured = blocked (tree/exclude) OR outside the include region
    unmeasured = result["occluded"].astype(bool) | outside.astype(bool)
    buf = (
        np.array([w, h], dtype="<i4").tobytes()
        + result["sun_fraction"].astype("<f4").tobytes()
        + result["confidence"].astype("<f4").tobytes()
        + unmeasured.astype(np.uint8).tobytes()
    )
    return Response(buf, mimetype="application/octet-stream",
                    headers={"Cache-Control": "no-store",
                             "X-Span-Hours": f"{float(result.get('span_hours', 0.0)):.3f}"})


@app.route("/api/roi", methods=["GET", "POST"])
def api_roi():
    if request.method == "GET":
        return jsonify({"shapes": load_shapes(CFG)})
    # POST: persist the drawn shapes, then re-analyze every day so the mask takes effect.
    shapes = (request.json or {}).get("shapes", [])
    save_shapes(CFG, shapes)
    reanalyzed = []
    for d in available_days(CFG):
        res = analyze_day(CFG, d)
        if res is not None:
            save_analysis(CFG, d, res)
            reanalyzed.append(d)
    return jsonify({"saved": len(load_shapes(CFG)), "reanalyzed": reanalyzed})


def main() -> None:
    ap = argparse.ArgumentParser(description="Sun-tracking dashboard.")
    ap.add_argument("--host", default=CFG.dashboard.host)
    ap.add_argument("--port", type=int, default=CFG.dashboard.port)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    print(f"[dashboard] http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
