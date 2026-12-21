"""Turn a backtest and a forecast into the folder the dashboard reads.

The layout (layout.py) reads one folder per city: forecast.csv, history.csv, the
backtest's comparison and scores (pooled and per area), trust.md, edges.csv,
geo.json (boundaries projected once into ready-to-draw SVG paths) and meta.json,
plus drivers.csv when the graph model was explained. `stage` writes it from the
package's own results, so nothing here retrains or re-forecasts.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import measures as ms
from ..backtest import BacktestResult
from ..city import City
from ..engine import make_split, make_window
from ..forecast import ForecastResult

WIDTH = 600.0
TOLERANCE = 0.7  # px after projection


class StageError(Exception):
    """A missing or mismatched input, in words a person can act on."""


# --- geometry ----------------------------------------------------------------

def _rings(geometry: dict):
    if geometry["type"] == "Polygon":
        return geometry["coordinates"]
    if geometry["type"] == "MultiPolygon":
        return [ring for poly in geometry["coordinates"] for ring in poly]
    return []


def _simplify(points: list[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
    """Douglas-Peucker on an open polyline."""
    if len(points) < 3:
        return points
    (x1, y1), (x2, y2) = points[0], points[-1]
    dx, dy = x2 - x1, y2 - y1
    norm = math.hypot(dx, dy) or 1e-12
    far, idx = 0.0, 0
    for i in range(1, len(points) - 1):
        px, py = points[i]
        d = abs(dy * px - dx * py + x2 * y1 - y2 * x1) / norm
        if d > far:
            far, idx = d, i
    if far <= tol:
        return [points[0], points[-1]]
    return _simplify(points[:idx + 1], tol)[:-1] + _simplify(points[idx:], tol)


def _simplify_ring(ring: list[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
    if len(ring) < 8:
        return ring
    x0, y0 = ring[0]
    far = max(range(len(ring)), key=lambda i: (ring[i][0] - x0) ** 2 + (ring[i][1] - y0) ** 2)
    return _simplify(ring[:far + 1], tol) + _simplify(ring[far:], tol)[1:]


def _projector(lons: list[float], lats: list[float]):
    """Equirectangular at the middle latitude, scaled to WIDTH px."""
    lat0 = (min(lats) + max(lats)) / 2
    kx = math.cos(math.radians(lat0))
    span = max((max(lons) - min(lons)) * kx, 1e-9)
    scale = WIDTH / span
    height = max((max(lats) - min(lats)) * scale, 1.0)

    def project(lon, lat):
        return ((lon - min(lons)) * kx * scale, (max(lats) - lat) * scale)

    return project, height


def geo_from_geojson(geojson: dict | str | Path, areas: list[str], id_col: str | None) -> dict:
    """Each area's outline as an SVG path plus its centroid, and every other
    feature (anchors, water, the rest of the region) as grey context."""
    if not isinstance(geojson, dict):
        geojson = json.loads(Path(geojson).read_text())
    features = geojson.get("features") or []
    if not features:
        raise StageError("The boundary file has no features.")
    if id_col is None:
        id_col = _guess_id_col(features, areas)

    def area_of(props: dict) -> str | None:
        value = props.get(id_col)
        return None if value is None else str(value).strip()

    rings_all = [r for f in features for r in _rings(f.get("geometry") or {})]
    lons = [x for r in rings_all for x, _ in r]
    lats = [y for r in rings_all for _, y in r]
    project, height = _projector(lons, lats)
    shapes: dict[str, list[str]] = {a: [] for a in areas}
    sums: dict[str, list[float]] = {}
    context: list[str] = []
    for f in features:
        area = area_of(f.get("properties") or {})
        parts = []
        for ring in _rings(f.get("geometry") or {}):
            pts = _simplify_ring([project(x, y) for x, y, *_ in ring], TOLERANCE)[:-1]
            if len(pts) < 3:
                continue
            parts.append("M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + "Z")
            if area in shapes:
                # Area-weighted centroid of the ring (shoelace), for labels and the network.
                a = cx = cy = 0.0
                for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
                    cross = x1 * y2 - x2 * y1
                    a += cross
                    cx += (x1 + x2) * cross
                    cy += (y1 + y2) * cross
                s = sums.setdefault(area, [0.0, 0.0, 0.0])
                s[0] += a
                s[1] += cx
                s[2] += cy
        if area in shapes:
            shapes[area].extend(parts)
        else:
            context.extend(parts)
    missing = sorted(a for a in areas if not shapes[a])
    if missing:
        raise StageError(f"No boundary in the boundary file ({id_col!r} property) for "
                         f"{', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}.")
    centroids = {}
    for a, s in sums.items():
        if abs(s[0]) > 1e-9:
            centroids[a] = (round(s[1] / (3 * s[0]), 1), round(s[2] / (3 * s[0]), 1))
    for a in areas:  # degenerate outlines: fall back to the mean vertex
        if a not in centroids:
            xy = [tuple(map(float, p.split(","))) for d in shapes[a]
                  for p in d.strip("MZ").replace("Z", "").split("L") if "," in p]
            centroids[a] = (round(float(np.mean([p[0] for p in xy])), 1),
                            round(float(np.mean([p[1] for p in xy])), 1))
    return {"viewBox": f"0 0 {WIDTH:.0f} {math.ceil(height)}",
            "areas": {a: {"d": "".join(shapes[a]), "c": centroids[a]} for a in areas},
            "context": "".join(context)}


def _guess_id_col(features: list[dict], areas: list[str]) -> str:
    wanted = set(areas)
    best, hits = None, 0
    for key in (features[0].get("properties") or {}):
        n = sum(str((f.get("properties") or {}).get(key, "")).strip() in wanted for f in features)
        if n > hits:
            best, hits = key, n
    if best is None:
        raise StageError("No property in the boundary file matches the area names; pass id_col.")
    return best


def geo_from_centroids(centroids: dict[str, tuple[float, float]], areas: list[str]) -> dict:
    """No boundary file: one dot per area at its centroid (lat, lon), so the map
    still shows where each area is and what it is forecast to do."""
    missing = [a for a in areas if a not in centroids]
    if missing:
        raise StageError(f"No centroid for {', '.join(missing[:5])}; give a boundary file.")
    lats = [float(centroids[a][0]) for a in areas]
    lons = [float(centroids[a][1]) for a in areas]
    project, height = _projector(lons, lats)
    pts = {a: project(float(centroids[a][1]), float(centroids[a][0])) for a in areas}
    # Dot size from the closest pair, so neighbouring dots never overlap.
    gaps = [math.dist(pts[a], pts[b]) for i, a in enumerate(areas) for b in areas[i + 1:]]
    r = max(6.0, min(28.0, 0.42 * min(gaps))) if gaps else 20.0
    pad = r + 4
    out = {}
    for a, (x, y) in pts.items():
        x, y = x + pad, y + pad
        out[a] = {"d": f"M{x - r:.1f},{y:.1f}a{r:.1f},{r:.1f} 0 1,0 {2 * r:.1f},0"
                       f"a{r:.1f},{r:.1f} 0 1,0 {-2 * r:.1f},0Z",
                  "c": (round(x, 1), round(y, 1))}
    return {"viewBox": f"0 0 {WIDTH + 2 * pad:.0f} {math.ceil(height + 2 * pad)}",
            "areas": out, "context": ""}


# --- scores ------------------------------------------------------------------

def area_scores(predictions: pd.DataFrame) -> pd.DataFrame | None:
    """Backtest scores per area (the package saves them pooled over areas), with
    the package's definitions: WIS = 2 x mean pinball loss over the quantiles."""
    p = predictions[predictions["actual"].notna()]
    if p.empty:
        return None
    qcols = [c for c in p.columns if c.startswith("q0")]
    levels = np.array([float(c[1:]) for c in qcols])
    q, y = p[qcols].to_numpy(), p["actual"].to_numpy()[:, None]
    pinball = np.where(y >= q, (y - q) * levels, (q - y) * (1 - levels))
    p = p.assign(wis=2 * pinball.mean(axis=1), abs_error=(p["predicted"] - p["actual"]).abs(),
                 covered95=p["actual"].between(p["lower"], p["upper"]),
                 covered50=p["actual"].between(p["q0.250"], p["q0.750"]))
    return (p.groupby(["model", "season", "horizon", "area"])
            .agg(n_cells=("wis", "size"), wis=("wis", "mean"), mae=("abs_error", "mean"),
                 coverage95=("covered95", "mean"), coverage50=("covered50", "mean"))
            .reset_index())


def with_coverage50(scores: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Older backtests lack `coverage50`; it comes from the saved predictions."""
    if "coverage50" in scores:
        return scores
    p = predictions[predictions["actual"].notna()]
    p = p.assign(covered50=(p["actual"] >= p["q0.250"]) & (p["actual"] <= p["q0.750"]))
    cover = p.groupby(["model", "season", "horizon"])["covered50"].mean().rename("coverage50")
    return scores.merge(cover.reset_index(), on=["model", "season", "horizon"], how="left")


def training_window(city: City, horizons, model: str = "gnn_st", horizon: int = 1,
                    anchor=None) -> dict | None:
    """The target weeks the graph model learned from and held out, by the split
    forecast() uses, so the dashboard can tell training seasons from the others."""
    from ..configs import resolve

    last = city.rates.index.max()
    future = pd.date_range(last + pd.Timedelta(days=7), periods=max(horizons), freq="7D")
    index = city.rates.index.append(future)
    window = make_window(resolve(model), horizon, future[0] if anchor is None else anchor,
                         future[-1])
    try:
        split = make_split(index, window, only_origin=len(city.rates) - 1)
    except Exception:  # noqa: BLE001 - the window is a nicety; the page works without it
        return None
    if not len(split.train):
        return None

    def span(origins):
        return [str(index[origins[0] + horizon].date()), str(index[origins[-1] + horizon].date())]

    return {"model": model, "horizon": horizon, "train_targets": span(split.train),
            "validation_targets": span(split.val) if len(split.val) else None}


# --- the folder --------------------------------------------------------------

def stage(city: City, forecast: ForecastResult, backtest: BacktestResult, out: str | Path, *,
          geo: dict, drivers: pd.DataFrame | None = None, label: str | None = None,
          extra_meta: dict | None = None) -> Path:
    """Write the dashboard folder for `city` into `out`.

    `forecast.table` should already hold every model to show, "persistence" (the
    reference, trust "reference") and the "avg" ensemble included; dashboard()
    adds both. `geo` comes from geo_from_geojson or geo_from_centroids."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    table = forecast.table.copy()
    if "gnn_st" not in set(table["model"]):
        raise StageError("The dashboard is built around the graph model (gnn_st); include it in "
                         "the forecast's models.")
    table["area"] = table["area"].astype(str)
    table.to_csv(out / "forecast.csv", index=False)

    history = city.rates.copy()
    history.index.name = "week"
    history.round(3).to_csv(out / "history.csv", date_format="%Y-%m-%d")

    backtest.comparison.to_csv(out / "backtest_comparison.csv", index=False)
    with_coverage50(backtest.scores, backtest.predictions).to_csv(
        out / "backtest_scores.csv", index=False)
    by_area = area_scores(backtest.predictions)
    if by_area is not None:
        by_area.to_csv(out / "backtest_area_scores.csv", index=False)

    (out / "trust.md").write_text("# Trust check\n\n" + "\n".join(
        f"- {n}" for n in forecast.warnings or ["Every model beat persistence in the backtest."])
        + "\n")

    edges = pd.DataFrame(city.edges, columns=["a", "b"])
    edges.to_csv(out / "edges.csv", index=False)
    missing = sorted(set(city.areas) - set(geo["areas"]))
    if missing:
        raise StageError(f"No boundary for {', '.join(missing[:5])}.")
    (out / "geo.json").write_text(json.dumps(geo, separators=(",", ":")))

    if drivers is not None and len(drivers):
        drivers.to_csv(out / "drivers.csv", index=False)

    origin = city.rates.index.max()
    models = [m for m in dict.fromkeys(table["model"]) if m != "persistence"]
    horizons = sorted(int(h) for h in table["horizon"].unique())
    members = [m for m in models if m != "avg"]
    meta = {
        "city": city.name, "label": label or city.label, "origin": str(origin.date()),
        "horizons": horizons, "models": members,
        "ensemble": ({"name": "avg", "members": members, "method": "quantile mean"}
                     if "avg" in models else None),
        "backtest": str(backtest.path) if backtest.path is not None else None,
        "backtest_seasons": backtest.meta.get("season_labels"),
        "training": training_window(city, horizons),
        "frozen_models": {"anchor": str((origin + pd.Timedelta(days=7)).date())},
        "issued": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "quick": bool(extra_meta and extra_meta.get("quick")),
        "weather": bool(city.has_weather),
        "measure": city.measure, "measure_label": city.measure_label,
        "measure_validated": ms.MEASURES[city.measure].validated,
        "context": {n: ms.describe(city.context_measure(n)) for n in city.context_nodes} or None,
        **(extra_meta or {}),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    return out
