"""Write a city's dashboard as one HTML file that opens offline, with no server.

Every view is rendered ahead of time (each area, weeks-ahead step, sort order,
severity line and audience) through the dashboard's layout (layout.build_tabs),
and a small page script shows the one that matches the controls. Styles, scripts
and the two download files are inlined, so the file makes no network requests:
open it straight from disk, a shared drive or an email attachment.

Ported from Boston Flu Outlook's export_html.py. Differences from a live Shiny
site, all small: the model ticks on the area tab hide lines rather than redraw
the chart, so its scale fits every model; and the forecast table has no column
filters.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import re
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
SERIES = ("s1", "s2", "s3", "s4", "s5", "sref")

STATIC_CSS = """
.mode-root[hidden], .variant[hidden] { display: none !important; }
""" + "".join(f".hide-{s} svg .{s}, .hide-{s} [data-series=\"{s}\"] {{ display: none; }}\n"
              for s in SERIES) + """
.static-slider { display: flex; align-items: center; gap: 10px; }
.static-range { flex: 1; min-width: 160px; }
.static-range .form-range { accent-color: var(--s1, var(--series-1)); }
.static-ticks { display: flex; justify-content: space-between; padding: 0 4px;
                font-size: 12px; color: var(--text-muted); }
.static-play { width: 34px; height: 30px; border: 1px solid var(--border); border-radius: 6px;
               background: var(--surface-1); color: var(--text-primary); line-height: 1; }
.static-theme { border: 1px solid var(--border); border-radius: 6px; padding: 4px 10px;
                background: var(--surface-1); color: var(--text-primary); font-size: 13px; }
.static-table { max-height: 520px; overflow: auto; }
.offline-note { color: var(--text-muted); font-size: 13px; margin: -8px 0 16px; }
"""

# Shows the pre-rendered variant that matches the controls; mirrors the server's
# reactive wiring in app.py (shared neighborhood across tabs, clicks on map shapes,
# the play button, downloads).
STATIC_JS = r"""
(function () {
  var CFG = JSON.parse(document.getElementById("outlook-config").textContent);
  var AREA_INPUTS = ["area", "drv_area", "sev_area"];
  function root() { return document.querySelector(".mode-root:not([hidden])"); }
  function find(r, id) { return r ? r.querySelector('[id="' + id + '"]') : null; }
  function value(r, id) {
    // The severity-lines switch sits in the top bar, outside both audiences' roots.
    var el = id === "basis" ? document.getElementById("basis") : find(r, id);
    if (!el) return null;
    if (el.tagName === "SELECT" || el.type === "range") return el.value;
    if (el.type === "checkbox") return el.checked ? "on" : "off";
    if (el.classList.contains("shiny-input-checkboxgroup"))
      return Array.prototype.map.call(el.querySelectorAll("input:checked"),
                                      function (i) { return i.value; });
    if (el.classList.contains("shiny-input-radiogroup")) {
      var c = el.querySelector("input:checked");
      return c ? c.value : null;
    }
    return null;
  }
  function ticked(r) {
    var v = value(r, "models");
    return v && v.length ? v : [CFG.primary];
  }
  // Same order as app.lead_first: the first ticked model gets the bands and the sentence.
  function lead(models) {
    for (var i = 0; i < CFG.order.length; i++)
      if (models.indexOf(CFG.order[i]) >= 0) return CFG.order[i];
    return CFG.primary;
  }
  function keyOf(r, spec) {
    return spec.split(",").map(function (id) {
      if (id === "models") return lead(ticked(r));
      var v = value(r, id);
      return v == null ? "" : v;
    }).join("|");
  }
  function update(r) {
    if (!r) return;
    r.querySelectorAll(".slot[data-for]").forEach(function (slot) {
      var k = keyOf(r, slot.getAttribute("data-for")), hit = null;
      var kids = slot.querySelectorAll(":scope > .variant");
      kids.forEach(function (v) { if (v.getAttribute("data-key") === k) hit = v; });
      hit = hit || kids[0];
      if (hit && hit.hasAttribute("data-ref")) {
        hit.appendChild(document.getElementById("t-" + hit.getAttribute("data-ref"))
                        .content.cloneNode(true));
        hit.removeAttribute("data-ref");
      }
      kids.forEach(function (v) { v.hidden = v !== hit; });
    });
    // Shiny's conditional panels, for the simple "input.x === 'y'" ones the app uses.
    r.querySelectorAll("[data-display-if]").forEach(function (el) {
      var m = /^input\.(\w+) === '([^']*)'$/.exec(el.getAttribute("data-display-if"));
      // Shiny's stylesheet hides them until its runtime adds this class.
      if (m) el.classList.toggle("shiny-conditional--shown", value(r, m[1]) === m[2]);
    });
    var shown = ticked(r);
    r.querySelectorAll('.slot[data-for="area,models,basis"]').forEach(function (slot) {
      Object.keys(CFG.classes).forEach(function (m) {
        slot.classList.toggle("hide-" + CFG.classes[m], shown.indexOf(m) < 0);
      });
    });
    // What the server draws as "selected" for the chosen area, done here instead.
    [["sev_click", "sev_area", ""], ["chi_click", "chi_area", "path"],
     ["drv_click", "drv_area", "svg.matrix "]].forEach(function (x) {
      var chosen = value(r, x[1]);
      r.querySelectorAll(x[2] + '[data-input="' + x[0] + '"]').forEach(function (el) {
        if (el.tagName === "LI") return;
        el.classList.toggle("selected", el.getAttribute("data-area") === chosen);
      });
    });
  }
  function setSelect(r, id, v) {
    var el = find(r, id);
    if (el && el.tagName === "SELECT" &&
        Array.prototype.some.call(el.options, function (o) { return o.value === v; })) el.value = v;
  }
  function showTab(r, name) {
    var a = r && r.querySelector('.nav-link[data-value="' + name + '"]');
    if (a && window.bootstrap) window.bootstrap.Tab.getOrCreateInstance(a).show();
  }
  function pick(name, area) {
    var r = root();
    if (name === "chi_click") {
      setSelect(r, "chi_area", area);
    } else if (name === "rec_click") {
      // The track-record map: score that area on its own, on the same tab.
      setSelect(r, "rec_area", area);
      var radio = find(r, "rec_view");
      var opt = radio && radio.querySelector('input[value="area"]');
      if (opt) opt.checked = true;
    } else {
      AREA_INPUTS.forEach(function (id) { setSelect(r, id, area); });
      if (name === "area_click") showTab(r, "detail");
    }
    update(r);
  }
  function switchMode(m) {
    var old = root(), next = document.querySelector('.mode-root[data-mode="' + m + '"]');
    if (!next || next === old) return;
    var area = value(old, "area"), tab = old && old.querySelector(".nav-link.active");
    if (old) old.hidden = true;
    next.hidden = false;
    if (area) AREA_INPUTS.forEach(function (id) { setSelect(next, id, area); });
    if (tab) showTab(next, tab.getAttribute("data-value"));
    update(next);
  }
  function themeLabel() {
    var b = document.getElementById("theme-toggle");
    if (b) b.textContent = document.documentElement.getAttribute("data-bs-theme") === "dark"
      ? "Light mode" : "Dark mode";
  }
  function stop(p) { clearInterval(p._timer); p._timer = null; p.textContent = "▶"; }

  document.addEventListener("change", function (e) {
    var t = e.target;
    if (t.id === "audience") { switchMode(t.value); return; }
    if (t.id === "basis") { document.querySelectorAll(".mode-root").forEach(update); return; }
    var r = t.closest && t.closest(".mode-root");
    if (!r) return;
    if (AREA_INPUTS.indexOf(t.id) >= 0)
      AREA_INPUTS.forEach(function (id) { setSelect(r, id, t.value); });
    update(r);
  });
  document.addEventListener("input", function (e) {
    if (e.target.type === "range") update(e.target.closest(".mode-root"));
  });
  document.addEventListener("click", function (e) {
    var t = e.target;
    if (!t.closest) return;
    if (t.closest('[id="to_drivers"]')) { e.preventDefault(); showTab(root(), "drivers"); return; }
    if (t.closest("#theme-toggle")) {
      var html = document.documentElement;
      html.setAttribute("data-bs-theme",
                        html.getAttribute("data-bs-theme") === "dark" ? "light" : "dark");
      themeLabel();
      return;
    }
    var d = t.closest(".static-download");
    if (d) {
      e.preventDefault();
      var src = document.getElementById("file-" + d.getAttribute("data-file"));
      var a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([src.textContent], { type: "text/csv" }));
      a.download = src.getAttribute("data-filename");
      document.body.appendChild(a);
      a.click();
      setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 0);
      return;
    }
    var p = t.closest(".static-play");
    if (p) {
      var r = root(), s = find(r, p.getAttribute("data-for"));
      if (!s) return;
      if (p._timer) { stop(p); return; }
      if (+s.value >= +s.max) s.value = s.min;
      update(r);
      p.textContent = "❚❚";
      p._timer = setInterval(function () {
        if (+s.value >= +s.max) { stop(p); return; }
        s.value = +s.value + 1;
        update(r);
      }, +p.getAttribute("data-interval"));
    }
  });
  window.OutlookStatic = { pick: pick };
  document.querySelectorAll(".mode-root").forEach(update);
  themeLabel();
})();
"""


class ExportError(Exception):
    """A missing input; the command line turns it into exit status 2."""


def _shiny_file(rel: str) -> Path:
    spec = importlib.util.find_spec("shiny")
    if spec is None or spec.origin is None:
        raise ExportError('the dashboard needs shiny: pip install "areaFluForecast[dashboard]"')
    return Path(spec.origin).parent / rel


def _bootstrap_css() -> str:
    """Bootstrap plus the two stylesheets the app's cards and tabs pull in as
    dependencies (bslib's components, htmltools' fill layout)."""
    css = "\n".join(_shiny_file(f"www/shared/{rel}").read_text() for rel in (
        "bootstrap/bootstrap.min.css", "bslib/components/components.css",
        "htmltools/fill/fill.css"))
    # Bootstrap's bundle pulls in web fonts and glyph icons from files beside it.
    # The page sets its own system fonts and uses no icons, so drop them rather than
    # leave requests for files that are not there.
    css = re.sub(r'@import\s+url\([^)]*\)\s*;?', "", css)
    css = re.sub(r"@font-face\s*\{[^}]*\}", "", css)
    return css


def _script_text(text: str) -> str:
    if "</script" in text.lower():
        raise ExportError("an inlined file contains '</script', which would end the page early")
    return text


def build(folder: str | Path, info: dict, *, made: dt.date | None = None) -> str:
    """The whole dashboard as one HTML string, from a staged folder (stage.stage)
    and the city's wording (CityInfo.as_dict())."""
    from shiny import ui

    from . import charts
    from . import data as D
    from . import layout as A

    B = D.load(folder, info)
    hmax = max(B.horizons)
    bases = list(D.BASES) if B.has_severity else [D.DEFAULT_BASIS]
    order = A.lead_first(B.models)

    # Each variant's content is stored once as a <template> (inert until used; views
    # that come out the same for both audiences are shared) and copied in the first
    # time the controls ask for it, so the page opens without building every view.
    templates: dict[str, str] = {}

    def slot(spec: str, items):
        cells = []
        for key, body in items:
            html = str(body)
            ref = hashlib.sha1(html.encode()).hexdigest()[:16]
            templates.setdefault(ref, html)
            cells.append(ui.div(class_="variant", hidden="",
                                **{"data-key": key, "data-ref": ref}))
        return ui.div(*cells, class_="slot", **{"data-for": spec})

    def table_html(city, model):
        if model not in city.models:
            return ui.p(f"{D.MODEL_SHORT.get(model, model)} has no {city.label} forecast.",
                        class_="empty")
        df = A.table_frame(city, model)
        return ui.div(ui.tags.table(
            ui.tags.thead(ui.tags.tr(*[ui.tags.th(c) for c in df.columns])),
            ui.tags.tbody(*[ui.tags.tr(*[ui.tags.td(str(v)) for v in row])
                            for row in df.itertuples(index=False)]),
            class_="score-table"), class_="static-table")

    def outputs(m: str):
        analyst = m == "analyst"

        def out(name: str):
            if name in ("city_map", "city_ranked"):
                if name == "city_map":
                    return slot("h,basis", ((f"{h}|{b}", A.map_block(B, h, None, "area_click", b))
                                            for h in range(0, hmax + 1) for b in bases))
                return slot("h,basis", ((f"{h}|{b}", A.ranked_block(B, h, "area_click", basis=b))
                                        for h in range(0, hmax + 1) for b in bases))
            if name == "city_citywide":
                return A.citywide_block(B, m)
            if name == "detail_body":
                return slot("area,models,basis", (
                    (f"{a}|{lead}|{b}", A.detail_html(B, a, order[order.index(lead):], b))
                    for a in B.areas for lead in order for b in bases))
            if name == "detail_ribbons":
                if B.season_roles():
                    return slot("area,ribbon_set", ((f"{a}|{w}", A.ribbons_block(B, a, w))
                                                    for a in B.areas for w in A.RIBBON_SETS))
                return slot("area", ((a, A.ribbons_block(B, a)) for a in B.areas))
            if name == "drv_body":
                # Same pieces as app.drivers_body; the matrix depends only on the week
                # ahead, and the page script marks the chosen row.
                pairs = [(a, h) for a in B.areas for h in B.horizons]
                return ui.div(
                    slot("drv_area,drv_h", ((f"{a}|{h}", A.drivers_top(B, a, h, analyst))
                                            for a, h in pairs)),
                    slot("drv_h", ((str(h), A.matrix_block(B, None, h, "drv_click"))
                                   for h in B.horizons)),
                    slot("drv_area,drv_h", ((f"{a}|{h}", A.drivers_bottom(B, a, h, analyst))
                                            for a, h in pairs)))
            if name == "multiples":
                return slot("sort,shared,basis", (
                    (f"{s}|{'on' if on else 'off'}|{b}", A.multiples_html(B, s, on, b))
                    for s in A.SORTS for on in (True, False) for b in bases))
            if name == "sev_overview":
                # Same pieces as app.severity_overview; the grid is the same for every
                # line and week, and the page script marks the chosen neighborhood.
                return ui.div(
                    slot("sev_line,sev_h,basis", (
                        (f"{line}|{h}|{b}", A.severity_table(B, None, line, h, b))
                        for line, _ in charts.SEV_LINES for h in B.horizons for b in bases)),
                    slot("basis", ((b, A.severity_grid_block(B, None, b)) for b in bases)))
            if name == "sev_detail":
                return slot("sev_area,basis", ((f"{a}|{b}", A.severity_area_block(B, a, b))
                                               for a in B.areas for b in bases))
            if name == "rec_body":
                # Keyed on both controls; the citywide variants are one template.
                return slot("rec_view,rec_area", (
                    (f"{v}|{a}", A.record_body(B, m, v, a))
                    for v in A.REC_VIEWS for a in B.areas))
            if name == "lookback":
                origins = [str(A.pd.Timestamp(o).date()) for o in A.lookback_origins(B)]
                return slot("lb_origin,rec_view,rec_area", (
                    (f"{o}|{v}|{a}", A.lookback_block(B, o, a if v == "area" else A.CITYWIDE))
                    for o in origins for v in A.REC_VIEWS for a in B.areas))
            if name == "table":
                return slot("tbl_model", ((mdl, table_html(B, mdl)) for mdl in B.models))
            raise ExportError(f"export.py does not know the output {name!r}; add it.")

        return out

    def slider(id, label, lo, hi, value, interval):
        return ui.div(
            ui.tags.label(label, class_="control-label", for_=id),
            ui.div(ui.tags.button("▶", type="button", class_="static-play",
                                  **{"data-for": id, "data-interval": str(interval),
                                     "aria-label": f"Play {label.lower()}"}),
                   ui.div(ui.tags.input(type="range", id=id, min=str(lo), max=str(hi),
                                        value=str(value), step="1", class_="form-range"),
                          ui.div(*[ui.span(str(i)) for i in range(lo, hi + 1)],
                                 class_="static-ticks"),
                          class_="static-range"),
                   class_="static-slider"),
            class_="form-group shiny-input-container")

    def download(id, label):
        return ui.tags.a(label, href="#", class_="btn btn-default static-download",
                         **{"data-file": id})

    roots = []
    for m in A.V.MODES:
        tabs = A.build_tabs(B, m, B.areas[0], "all", out=outputs(m), slider=slider,
                            download=download, table_out=outputs(m))
        html = str(ui.div(tabs))
        # The audiences share a page: keep their radio and checkbox groups, and the
        # tab panes their tabs point at (#tab-nav-0, ...), apart.
        html = re.sub(r' name="([^"]+)"', lambda g, m=m: f' name="{m}-{g.group(1)}"', html)
        html = re.sub(r'(["#])tab-nav-(\d+)"', lambda g, m=m: f'{g.group(1)}tab-nav-{m}-{g.group(2)}"',
                      html)
        roots.append(f'<div class="mode-root" data-mode="{m}"{"" if m == A.V.DEFAULT_MODE else " hidden"}>'
                     f"{html}</div>")
    body = "".join(roots)
    # bslib's card script needs the Shiny runtime; the cards look the same without it.
    body = re.sub(r'<script data-bslib-card-init="">.*?</script>', "", body, flags=re.S)

    made = made or dt.date.today()
    note = (f"Made {made:%b %-d, %Y} from the forecast of week {A.week_span(B.origin)}. "
            "It does not update: make a new one each week.")
    theme = ui.tags.button("Dark mode", type="button", id="theme-toggle", class_="static-theme")
    config = {"primary": D.PRIMARY, "order": order,
              "classes": {mdl: D.MODEL_CLASS.get(mdl, "s1") for mdl in B.models}}
    files = {"dl_csv": (A.download_name(B, "csv"), B.forecast.to_csv(index=False)),
             "dl_flusight": (A.download_name(B, "flusight"), D.flusight(B).to_csv(index=False))}
    template_tags = "".join(f'<template id="t-{ref}">{html}</template>'
                            for ref, html in templates.items())
    file_tags = "".join(
        f'<script type="text/csv" id="file-{k}" data-filename="{charts.esc(name)}">'
        f"{_script_text(text)}</script>" for k, (name, text) in files.items())

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>{charts.esc(B.info["title"])}</title>
<style>{_bootstrap_css()}</style>
<style>{(ASSETS / "styles.css").read_text()}</style>
<style>{STATIC_CSS}</style>
<script>{A.THEME_SCRIPT}</script>
</head>
<body>
<div class="container-fluid">
{A.topbar(B, theme=theme)}
<p class="offline-note">{charts.esc(note)}</p>
{body}
{A.footer(B)}
</div>
<noscript><p class="banner">This page needs JavaScript switched on to show its charts.</p></noscript>
{template_tags}
<script type="application/json" id="outlook-config">{json.dumps(config)}</script>
{file_tags}
<script>{_script_text(_shiny_file("www/shared/bootstrap/bootstrap.bundle.min.js").read_text())}</script>
<script>{_script_text((ASSETS / "app.js").read_text())}</script>
<script>{STATIC_JS}</script>
</body>
</html>
"""
    # The file must stand alone: nothing fetched from anywhere when it opens.
    external = re.findall(r'<(?:script|link|img|iframe)\b[^>]*\b(?:src|href)="(?!#|data:)[^"]*"',
                          page) + re.findall(r"@import|url\((?![\"']?(?:data:|#))", page)
    if external:
        raise ExportError(f"the page would load outside files: {external[:3]}")
    return page


def write_html(folder: str | Path, info: dict, out: str | Path, *,
               made: dt.date | None = None) -> Path:
    """build() into the file `out`."""
    page = build(folder, info, made=made)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out
