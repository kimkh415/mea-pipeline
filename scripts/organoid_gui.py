"""Draw the organoids on a chip's sorted units, then analyse each: sorter folder -> organoids.json, metrics.

Drawing needs numpy, pandas and matplotlib; the analysis (split + `mea run`) needs the mea package.

    python organoid_gui.py SORT_DIR                      # draw, name, save, run with progress
    python organoid_gui.py SORT_DIR --regions R.json --save-only   # no window: re-assign, write
    python organoid_gui.py SORT_DIR --run                # no window: save, split, analyse
"""
from __future__ import annotations
import argparse
import datetime
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
RESERVED = ("_raw", "_cleaned", "_QC", "_QCmanual", "_curated_QCmanual",   # mea.discovery.STAGE_OF
            "_Analyzed", "_Compiled")
VARIANTS = ("curated", "integrated")
PITCH_UM = 60.0                 # electrode pitch; peak_chan_x/y are in um
MIN_HZ = 0.1                    # coloured: baseline >= 0.1 Hz
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8f5bd6", "#d6457a", "#4bb3c9", "#7a6a55"]
MAP_ROWS = (("#2a78d6", "good/mua, baseline ≥ 0.1 Hz"),     # dot colour, meaning
            ("#c8ccd2", "any other unit"))
MAP_NOTE = ("A dot is a unit at its peak electrode, coloured by\n"
            "TTX / baseline rate. A unit joins an organoid when\n"
            "its peak electrode is inside the outline.")
KEYS = (("click", "add a point; click the first point to close"),
        ("Enter", "keep the typed ID (empty: org1, org2, ...)"),
        ("r", "rename: press r, then click a region"),
        ("u", "undo the last region"),
        ("Esc", "drop the outline being drawn"),
        ("s", "save organoids.json + .png"),
        ("q", "quit"))
INK, MUTED, RED, GREEN, ORANGE = "#1f2630", "#5c6672", "#c0392b", "#1e8e5a", "#d68400"
LINE = .034                     # panel row height, axes fraction

STEPS = (                       # (name, what it does: shown while it runs)
    ("Draw organoids", "Outline each organoid on the unit map and give it an ID. "
                       "Units outside every outline are left out."),
    ("Save the map", "Writing organoids.json and organoids.png next to the sort."),
    ("Split the sort", "Copying each organoid's units and spikes into its own folder, "
                       "so each organoid is analysed as a separate recording."),
    ("Load organoid", "Reading {org}'s spikes and the condition boundaries ({conds})."),
    ("Unit QC", "Removing units that aren't single neurons: refractory-period echoes, silent units, "
                "units TTX doesn't silence, and abnormally tonic or noisy units."),
    ("Crosstalk check", "Finding unit pairs that fire together too often (one neuron picked up on "
                        "neighbouring electrodes), confirmed against shuffled spike trains."),
    ("Final unit selection", "Dropping units below the activity threshold and crosstalk duplicates, "
                             "then keeping bombcell good/MUA units."),
    ("Compute metrics", "Per condition: firing rates, single-unit bursting, network bursts and burst families."),
    ("Draw figures", "Saving {org}'s results, then drawing the raster, activity per condition, "
                     "electrode map and QC figures."),
    ("Compile", "Joining all organoids into one table, one row per organoid x condition (compiled.wide.csv)."),
)
PER_ORG = range(3, 9)           # steps run once per organoid (0-based)
STAGE_STEP = {"qc_general": 4, "qc_crosstalk": 5, "qc_manual": 6, "integrate": 6, "quantify": 7}
MIN_UNITS = 5                   # fewer kept units: network metrics flagged
ICON = {"wait": ("·", MUTED), "run": ("▶", "#2a78d6"), "done": ("✓", GREEN),
        "warn": ("!", ORANGE), "fail": ("✗", RED)}
ANSI = re.compile(r"\x1b\[[0-9;]*m")


# --- data ---
def load_units(d):
    """Sorter folder -> units frame (cluster, x, y, type, rate per condition) and condition names."""
    meta = pd.read_csv(d / "metadata.csv")
    rd = pd.read_csv(d / "recording_data.csv")
    st = np.load(d / "spike_times.npy").ravel().astype(np.int64)
    sc = np.load(d / "spike_clusters.npy").ravel().astype(np.int64)
    cid = np.asarray(meta["new_cluster_id"] if "new_cluster_id" in meta else meta["cluster_id"], np.int64)
    u = pd.DataFrame({"cluster": cid, "x": meta["peak_chan_x"] / PITCH_UM, "y": meta["peak_chan_y"] / PITCH_UM,
                      "type": meta["unitType"] if "unitType" in meta else meta["unit_type"]})
    names = [str(n) for n in rd["recording_name"]]
    for n, r in zip(names, rd.itertuples()):
        sel = (st > r.sample_start) & (st < r.sample_end)          # both ends exclusive, as the importer
        dur = (r.sample_end - r.sample_start) / float(r.sampling_freq)
        u[n] = np.bincount(sc[sel], minlength=cid.max() + 1)[cid] / dur
    return u, names


def unit_colour(u, names):
    """-> (values, label, real mask): TTX / baseline rate, or baseline rate without a TTX condition."""
    ttx = [n for n in names if "ttx" in n.lower()]
    base = next((n for n in names if n not in ttx), names[0])
    real = u["type"].isin([1, 2]).to_numpy() & (u[base].to_numpy() >= MIN_HZ)   # good/mua, active
    if ttx:
        return np.clip(u[ttx[0]] / u[base].where(u[base] > 0), 0, 1.5).to_numpy(), "TTX / baseline rate", real
    return np.log10(u[base].clip(lower=1e-3)).to_numpy(), "log10 baseline rate (Hz)", real


def check_id(oid):
    """-> error text, or '' if `oid` is a usable organoid ID (folder-safe, no pipeline suffix)."""
    if not ID_RE.match(oid):
        return f"ID {oid!r}: use only letters, digits, '-' and '_'"
    if oid in VARIANTS or any(("_" + oid).endswith(s) for s in RESERVED):
        return f"ID {oid!r} clashes with a pipeline file suffix"
    return ""


def assign(u, regions):
    """Regions [{id, polygon}] -> (cluster lists per region, unassigned clusters, error text)."""
    from matplotlib.path import Path as MPath
    xy = u[["x", "y"]].to_numpy()
    inside = np.array([MPath(np.asarray(r["polygon"], float)).contains_points(xy) for r in regions]) \
        if regions else np.zeros((0, len(u)), bool)
    errs = []
    ids = [r["id"] for r in regions]
    errs += [e for e in map(check_id, ids) if e]
    errs += [f"ID {i!r} is used twice" for i in sorted({i for i in ids if ids.count(i) > 1})]
    both = inside.sum(0) > 1
    if both.any():
        errs.append(f"{int(both.sum())} units fall in two regions; redraw so regions don't overlap")
    if not regions:
        errs.append("no regions drawn")
    cl = u["cluster"].to_numpy()
    return ([cl[m].tolist() for m in inside], cl[inside.sum(0) == 0].tolist(), "; ".join(errs))


# --- output ---
def draw_map(ax, u, names, cax=None):
    """Units on the 64 x 64 array, coloured by TTX sensitivity; returns the scatter."""
    val, label, real = unit_colour(u, names)
    ax.scatter(u["x"][~real], u["y"][~real], s=5, c="#c8ccd2", lw=0)
    cmap, vmin, vmax = ("coolwarm", 0, 1.5) if label.startswith("TTX") else ("magma_r", -1, 1.5)
    sc = ax.scatter(u["x"][real], u["y"][real], s=14, c=val[real], cmap=cmap, vmin=vmin, vmax=vmax, lw=0)
    ax.set_xlim(-.5, 63.5); ax.set_ylim(-.5, 63.5); ax.set_aspect("equal")
    ax.set_xticks([0, 16, 32, 48, 63]); ax.set_yticks([0, 16, 32, 48, 63]); ax.tick_params(labelsize=7)
    if cax is not None:
        import matplotlib.pyplot as plt
        plt.colorbar(sc, cax=cax, label=label)
    return sc


def draw_region(ax, r, k):
    """Outline and ID label of one region -> artists."""
    from matplotlib.patches import Polygon
    p = np.asarray(r["polygon"], float)
    patch = ax.add_patch(Polygon(p, closed=True, fill=False, ec=COLOURS[k % len(COLOURS)], lw=2))
    txt = ax.text(*p.mean(0), r["id"], ha="center", va="center", fontsize=12, weight="bold",
                  color=COLOURS[k % len(COLOURS)], bbox=dict(fc="white", ec="none", alpha=.7, pad=1))
    return [patch, txt]


def save(d, out, u, names, regions):
    """Write organoids.json and organoids.png into `out` -> (json path, error text)."""
    clusters, unassigned, err = assign(u, regions)
    if err:
        return None, err
    doc = {"version": 1, "prefix": d.name, "sort_dir": str(d),
           "created": datetime.datetime.now().isoformat(timespec="seconds"),
           "coords": "electrode index (peak_chan_x/y / 60)",
           "organoids": [{"id": r["id"], "polygon": np.round(np.asarray(r["polygon"], float), 2).tolist(),
                          "clusters": c} for r, c in zip(regions, clusters)],
           "unassigned": unassigned}
    out.mkdir(parents=True, exist_ok=True)
    f = out / "organoids.json"
    f.write_text(json.dumps(doc, indent=1))
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6.4))
    draw_map(ax, u, names, cax=ax.inset_axes([1.03, 0, .04, 1]))
    for k, r in enumerate(regions):
        draw_region(ax, r, k)
    ax.set_title(f"{d.name}: " + ", ".join(f"{r['id']} ({len(c)})" for r, c in zip(regions, clusters))
                 + f"; {len(unassigned)} unassigned units", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(out / "organoids.png", dpi=130); plt.close(fig)
    return f, ""


# --- analysis ---
def chip_prefix(d):
    """Sorter folder -> recording prefix, as `mea split` names the organoids."""
    f = d / "sort_provenance.json"
    try:
        return json.loads(f.read_text()).get("recording") or d.name
    except (OSError, ValueError, AttributeError):
        return d.name


def results_root(d):
    """Default analysis folder: MEA_FINAL/<prefix>/organoids for an archived sort, else <sort>_organoids beside it."""
    if d.parent.name == "sort" and d.parent.parent.name == "pipeline":
        return d.parents[2] / "organoids"
    return d.parent / f"{d.name}_organoids"


def short_cond(name, prefix):
    """'<prefix>_Baseline.brw' -> 'Baseline'."""
    s = name[len(prefix) + 1:] if name.startswith(prefix + "_") else name
    return s[:-4] if s.endswith(".brw") else s


class Runner:
    """Split + `mea run` in a background thread -> events (kind, step, organoid, text, time) on `q`."""

    def __init__(self, d, regions_json, root):
        self.d, self.map, self.root = d, regions_json, root
        self.prefix = chip_prefix(d)
        self.q, self.proc, self.stopped = queue.Queue(), None, False
        self.org = self.step = self.units = self.before = None
        self.compiled = ""

    def emit(self, kind, step=None, org=None, text=""):
        self.q.put((kind, step, org, text, time.time()))

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()

    def stop(self):
        self.stopped = True
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()

    def run(self):
        try:
            rc = self._run()
        except Exception as e:                                   # noqa: BLE001
            self.emit("fail", self.step, self.org, f"{type(e).__name__}: {e}"); rc = 1
        self.emit("finished", text=str(rc))

    def _run(self):
        from mea.organoids import split
        sd, rd = self.root / "split", self.root / "results"
        self.step = 2; self.emit("start", 2)
        # Earlier runs of this chip are replaced, never mixed with this map
        for p in [*sd.glob(self.prefix + "_*"), *rd.glob(self.prefix + "_*.mea"), rd / "compiled"]:
            if p.is_dir():
                shutil.rmtree(p)
        r = split(self.d, self.map, sd)
        for o in r["organoids"]:
            self.emit("org", org=o["id"], text=f"{o['n_units']} units")
        self.emit("done", 2, text=f"{len(r['organoids'])} folders; {r['n_units_unassigned']} units left out")
        rd.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "mea.cli", "run", "--input", str(sd), "--out", str(rd)]
        if os.environ.get("MEA_CONFIG"):                         # project settings (--config or mea.env)
            cmd += ["--config", os.environ["MEA_CONFIG"]]
        env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1", "MEA_PROGRESS": "1"}
        with open(self.root / "run.log", "w") as log:
            log.write(" ".join(cmd) + "\n")
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, env=env, bufsize=1)
            for line in self.proc.stdout:
                log.write(line); log.flush()
                self.parse(ANSI.sub("", line).strip())
            rc = self.proc.wait()
        self.close_org()
        if self.stopped:
            self.emit("fail", self.step, self.org, "stopped"); return 1
        return rc

    def go(self, step):
        self.step, self.before = step, self.units
        self.emit("start", step, self.org)

    def close_org(self):
        """A figure step with no figure line (plots off) ends with the organoid."""
        if self.org is not None and self.step == 8:
            self.emit("done", 8, self.org, "")

    def parse(self, s):
        """One `mea run` output line -> events."""
        if m := re.match(r"=== (.+) ===$", s):
            self.close_org()
            if m[1] == "compile":
                self.org = None; self.go(9)
            else:
                self.org, self.units = m[1][len(self.prefix) + 1:], None
                self.go(3)
        elif self.step == 9:
            if m := re.match(r"(\d+) recordings, (\d+) conditions", s):
                self.compiled = f"{m[1]} organoids x {int(m[2]) // max(int(m[1]), 1)} conditions"
            elif s.startswith("wrote ") and s.endswith(".wide.csv"):
                self.emit("done", 9, text=self.compiled or "written")
            elif m := re.match(r"fail compile: (.*)", s):
                self.emit("fail", 9, text=m[1])
        elif self.org is None:
            return
        elif m := re.match(r"progress: (.*)\|(\d+)\|(\d+)\|(.*)$", s):
            self.emit("detail", 7, self.org, f"{short_cond(m[1], self.prefix)} ({m[2]} of {m[3]})|{m[4]}")
            return
        elif m := re.match(r"imported .*\((\d+) units, ([\d,]+) spikes\)", s):
            self.units = int(m[1])
            self.emit("done", 3, self.org, f"{m[1]} units, {m[2]} spikes"); self.go(4)
        elif m := re.match(r"(\d+) -> (\d+) units$", s):
            self.units = int(m[2])
        elif m := re.match(r"ok\s+(\w+)\s", s):
            k = STAGE_STEP.get(m[1])
            if k is None or m[1] == "qc_manual":              # step 7 ends with integrate
                return
            if k == 6 and self.units is not None and self.units < MIN_UNITS:
                self.emit("warn", 6, self.org, f"{self.before} → {self.units} units: too few for network metrics")
            else:
                self.emit("done", k, self.org, {4: f"{self.before} → {self.units} units", 5: "pairs checked",
                                                6: f"{self.before} → {self.units} units kept"}.get(k, ""))
            self.go(k + 1)
        elif m := re.match(r"(fail|skip)\s+(\w+): (.*)", s):
            k = STAGE_STEP.get(m[2], self.step)
            self.emit("fail" if m[1] == "fail" else "warn", k, self.org, m[3])
        elif m := re.match(r"wrote (.+\.mea)$", s):
            self.emit("result", 7, self.org, self.bursts(Path(m[1])))
        elif m := re.match(r"(\d+) figures -> ", s):
            self.emit("done", 8, self.org, f"{m[1]} figures"); self.step = None
        elif m := re.match(r"figure (\S+) failed: (.*)", s):
            self.emit("warn", 8, self.org, f"figure {m[1]} failed")
        elif "nothing to run" in s or "no usable input" in s:
            self.emit("fail", self.step, self.org, s)

    def bursts(self, store):
        """Network bursts per condition, from the organoid's metrics."""
        try:
            m = pd.read_parquet(store / "artifacts" / "quantify.metrics.parquet")
        except Exception:                                        # noqa: BLE001
            return ""
        m = m[(m["level"] == "C_network") & (m["metric"] == "nBurst")]
        return "network bursts: " + ", ".join(
            f"{short_cond(c, self.prefix)} {'-' if pd.isna(v) else int(v)}" for c, v in zip(m["condition"], m["value"]))


class Progress:
    """Step states for the panel: chip steps 1-3 and 10, steps 4-9 per organoid."""

    def __init__(self, ids):
        self.ids = list(ids)
        cell = lambda: {"state": "wait", "text": "", "t0": None, "t1": None}   # noqa: E731
        self.chip = {k: cell() for k in (0, 1, 2, 9)}
        self.orgs = {o: {k: cell() for k in PER_ORG} for o in self.ids}
        self.note = {o: "" for o in self.ids}
        self.step, self.org, self.shown = None, None, None       # running step; organoid on show
        self.detail = ""                                         # step 8: "<condition> (k of n)|what"
        self.t0, self.t1, self.rc, self.errors = time.time(), None, None, []

    def cell(self, step, org):
        return self.orgs[org][step] if step in PER_ORG and org in self.orgs else self.chip.get(step)

    def apply(self, ev):
        kind, step, org, text, now = ev
        if kind == "org":
            self.note[org] = text; return
        if kind == "finished":
            self.rc, self.t1, self.step = int(text), now, None; return
        if kind == "detail":
            self.detail = text; return
        c = self.cell(step, org) if step is not None else None
        if c is None:
            self.errors.append(text); return
        if kind == "start":
            c.update(state="run", t0=now); self.step, self.org, self.detail = step, org, ""
            if org is not None:
                self.shown = org
        elif kind == "result":
            c["text"] = text
        else:                                                    # done, warn, fail; never downgraded
            rank = ("wait", "run", "done", "warn", "fail")
            if c["state"] in ("warn", "fail"):
                c["text"] = f"{c['text']}; {text}" if text and text != c["text"] and kind != "done" else c["text"]
                kind = max(kind, c["state"], key=rank.index)
            else:
                c["text"] = text or c["text"]
            c["state"] = kind; c["t1"] = now

    def org_state(self, o):
        s = [c["state"] for c in self.orgs[o].values()]
        for k in ("fail", "run", "warn"):
            if k in s:
                return k
        return "done" if all(x == "done" for x in s) else "wait"

    def summary(self, o):
        """One line per organoid for the list."""
        st, c = self.org_state(o), self.orgs[o]
        if st == "wait":
            return "waiting" + (f" · {self.note[o]}" if self.note[o] else "")
        if st == "run" and self.step in PER_ORG:
            return f"step {self.step + 1}: {STEPS[self.step][0]}"
        bad = next((c[k] for k in PER_ORG if c[k]["state"] in ("fail", "warn")), None)
        if bad is not None:
            return bad["text"]
        return f"{c[6]['text'].split('→')[-1].strip()} · {c[8]['text']}".strip(" ·")

    def failed(self):
        return [o for o in self.ids if self.org_state(o) == "fail"] + (["compile"] if self.chip[9]["state"] == "fail" else [])


def clock(s):
    return f"{s:.1f} s" if s < 60 else f"{int(s // 60)}:{int(s % 60):02d}"


def clip(s, n):
    return s if len(s) <= n else s[:n - 1] + "…"


# --- GUI ---
class App:
    """Polygon drawing, naming and saving on one chip's unit map, then the analysis with progress."""

    def __init__(self, d, out, u, names, regions, root):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, TextBox
        for k in ("keymap.save", "keymap.quit", "keymap.home", "keymap.back"):   # free s, q, r, u
            plt.rcParams[k] = [c for c in plt.rcParams[k] if c not in ("s", "q", "r", "u")]
        self.d, self.out, self.u, self.names, self.root = d, out, u, names, root
        self.regions, self.artists = [], []
        self.runner = self.prog = self.timer = None
        self.pending, self.renaming, self.dirty, self.quit_armed = None, None, False, False
        self.fig = plt.figure(figsize=(12, 7.6))
        self.ax = self.fig.add_axes([.05, .15, .58, .8])
        draw_map(self.ax, u, names, cax=self.ax.inset_axes([1.02, 0, .03, 1]))
        self.ax.set_title(d.name, fontsize=10, loc="left")
        self.info = self.fig.add_axes([.70, .15, .29, .8]); self.info.set_axis_off()
        # status bar: one line along the bottom
        from matplotlib.patches import Rectangle
        bar = self.fig.add_axes([0, 0, 1, .034]); bar.set_axis_off(); bar.set_xlim(0, 1); bar.set_ylim(0, 1)
        bar.add_patch(Rectangle((0, 0), 1, 1, fc="#f3f5f8", ec="none")); bar.axhline(1, color="#dde1e6", lw=1)
        self.box = TextBox(self.fig.add_axes([.08, .055, .3, .042]), "ID ")
        self.box.on_submit(self.submit)
        self.fig.canvas.mpl_connect("key_press_event", self.key)
        self.fig.canvas.mpl_connect("button_press_event", self.click)
        self.fig.canvas.mpl_connect("close_event", lambda ev: self.runner and self.runner.stop())
        self.button = Button(self.fig.add_axes([.70, .055, .29, .042]), "Save and run analysis",
                             color="#e8eef7", hovercolor="#d3e0f2")
        self.button.on_clicked(self.run_clicked)
        self.msg_title = self.fig.text(.01, .017, "", va="center", fontsize=8.5, weight="bold", color=INK)
        # the message starts where the title ends, as drawn
        self.msg = self.fig.text(0, 0, "", fontsize=8.5, color=INK)
        self.msg.remove()
        from matplotlib.text import Annotation
        self.msg = self.fig.add_artist(Annotation("", xy=(1, .5), xycoords=self.msg_title, xytext=(7, 0),
                                                  textcoords="offset points", va="center", fontsize=8.5, color=INK))
        self.update_info()
        for r in regions:
            self.add(r["id"], r["polygon"], dirty=False)
        self.new_selector()
        self.status("loaded " + str(len(regions)) + " regions" if regions else "draw the first organoid")

    def new_selector(self):
        from matplotlib.widgets import PolygonSelector
        if getattr(self, "sel", None) is not None:
            self.sel.disconnect_events(); self.sel.set_visible(False)
        self.sel = PolygonSelector(self.ax, self.closed, useblit=False,
                                   props=dict(color="k", lw=1.5), handle_props=dict(markersize=4))

    def closed(self, verts):
        """Polygon closed -> wait for its ID in the box."""
        if len(verts) < 3:
            return
        self.pending = [list(map(float, v)) for v in verts]
        self.type_into("")
        self.status("type the ID, then Enter (empty: next default)")

    def submit(self, text):
        text = text.strip()
        if self.renaming is not None:
            k, self.renaming = self.renaming, None
            if text:
                self.regions[k]["id"] = text
                self.redraw(); self.dirty = True
            self.status(f"renamed to {text}" if text else "rename cancelled")
        elif self.pending is not None:
            oid = text or self.default_id()
            self.add(oid, self.pending)
            self.pending = None
            self.new_selector()
            self.status(f"added {oid}")
        self.set_box("")

    def type_into(self, text):
        """Fill the ID box and put the cursor in it."""
        self.set_box(text)
        try:
            self.box.begin_typing()
        except TypeError:                                   # matplotlib < 3.7 takes x
            self.box.begin_typing(None)

    def set_box(self, text):
        """Set the ID box without firing submit (set_val submits)."""
        self.box.eventson = False
        self.box.set_val(text)
        self.box.eventson = True

    def default_id(self):
        used, n = {r["id"] for r in self.regions}, 1
        while f"org{n}" in used:
            n += 1
        return f"org{n}"

    def add(self, oid, poly, dirty=True):
        self.regions.append({"id": oid, "polygon": poly})
        self.redraw(); self.dirty = self.dirty or dirty

    def redraw(self):
        for a in self.artists:
            a.remove()
        self.artists = [a for k, r in enumerate(self.regions) for a in draw_region(self.ax, r, k)]
        self.update_info(); self.fig.canvas.draw_idle()

    def update_info(self):
        if self.prog is not None:
            return self.show_progress()
        clusters, unassigned, err = assign(self.u, self.regions)
        ax = self.info
        ax.clear(); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        y = [1.0]

        def head(t):
            y[0] -= LINE * .4
            ax.text(0, y[0], t.upper(), fontsize=8, weight="bold", color=MUTED, va="top")
            ax.plot([0, 1], [y[0] - LINE * .75] * 2, color="#dde1e6", lw=.8)
            y[0] -= LINE * 1.1

        def row(left, right, colour=INK, dot=None):
            if dot:
                ax.plot(.03, y[0] - LINE * .3, "o", ms=6, color=dot, mec="none")
            else:
                ax.text(0, y[0], left, fontsize=9, weight="bold", color=colour, va="top")
            ax.text(.2, y[0], right, fontsize=9, color=INK if dot or colour != RED else RED, va="top")
            y[0] -= LINE

        head("Organoids")
        for k, (r, c) in enumerate(zip(self.regions, clusters)):
            row(r["id"], f"{len(c)} units", COLOURS[k % len(COLOURS)])
        if not self.regions:
            row("", "none drawn yet", MUTED)
        row("left out", f"{len(unassigned)} of {len(self.u)} units", MUTED)
        if err and self.regions:
            for e in err.split("; "):
                row("", e, RED)
        y[0] -= LINE * .5
        head("Map")
        for colour, meaning in MAP_ROWS:
            row("", meaning, dot=colour)
        ax.text(0, y[0] - LINE * .1, MAP_NOTE, fontsize=8.5, color=MUTED, va="top", linespacing=1.4)
        y[0] -= LINE * 3.4
        head("Keys")
        for k, what in KEYS:
            row(k, what)

    # --- analysis ---
    def run_clicked(self, _ev):
        if self.prog is not None:
            if self.prog.rc is not None:
                open_folder(self.root)
            return
        if self.pending is not None or self.renaming is not None:
            return self.status("finish the outline or rename first", warn=True)
        try:
            import mea.organoids                                 # noqa: F401
        except ImportError:
            return self.status("the analysis needs the mea package: start this script with the mea "
                               "environment's python (README: Several organoids on one chip)", warn=True)
        clusters, unassigned, _ = assign(self.u, self.regions)
        f, err = save(self.d, self.out, self.u, self.names, self.regions)
        if err:
            return self.status("not saved: " + err, warn=True)
        self.dirty = False
        self.colour = {r["id"]: COLOURS[k % len(COLOURS)] for k, r in enumerate(self.regions)}
        self.prog = Progress(sorted(r["id"] for r in self.regions))      # mea run's order
        now = time.time()
        self.prog.chip[0].update(state="done", t0=now, t1=now,
                                 text=f"{len(self.regions)} organoids; {len(unassigned)} units left out")
        self.prog.chip[1].update(state="done", t0=now, t1=now, text="organoids.json + .png")
        self.sel.set_active(False); self.sel.set_visible(False)
        self.box.ax.set_visible(False)
        self.button.label.set_text("Running ...")
        self.runner = Runner(self.d, f, self.root)
        self.runner.start()
        self.timer = self.fig.canvas.new_timer(interval=250)
        self.timer.add_callback(self.poll)
        self.timer.start()
        self.poll()

    def poll(self):
        """Drain the runner's events, redraw the panel and the step description."""
        while True:
            try:
                self.prog.apply(self.runner.q.get_nowait())
            except queue.Empty:
                break
        self.show_progress()
        p = self.prog
        if p.rc is None:
            if p.step is not None:
                conds = ", ".join(short_cond(n, self.runner.prefix) for n in self.names)
                what = STEPS[p.step][1].format(org=p.org, conds=conds)
                on = f"  ·  organoid {p.org}" if p.org is not None else ""
                if p.step == 7 and p.detail:                     # which condition, which metric
                    cond, what = p.detail.split("|", 1)
                    on += f"  ·  {cond}"
                    what = what[0].upper() + what[1:] + "."
                self.status(what, title=f"Step {p.step + 1} of {len(STEPS)}  ·  {STEPS[p.step][0]}{on}")
        else:
            self.timer.stop()
            bad = p.failed()
            took = clock(p.t1 - p.t0)
            self.status(f"Results: {self.root / 'results'}   (the button opens it; full output: run.log)",
                        title=(f"Finished with errors ({', '.join(bad) or 'see run.log'}) in {took}"
                               if bad or p.rc else f"Done in {took}"), warn=bool(bad or p.rc))
            self.button.label.set_text("Open results folder")
            print("finished:", self.root)
        self.fig.canvas.draw_idle()

    def show_progress(self):
        p, ax = self.prog, self.info
        ax.clear(); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        L = .03
        y = [1.0]

        def head(t):
            y[0] -= L * .5
            ax.text(0, y[0], t.upper(), fontsize=8, weight="bold", color=MUTED, va="top")
            ax.plot([0, 1], [y[0] - L * .8] * 2, color="#dde1e6", lw=.8)
            y[0] -= L * 1.15

        def step(k, c):
            icon, colour = ICON[c["state"]]
            ax.text(0, y[0], icon, fontsize=9, color=colour, va="top", weight="bold")
            ax.text(.06, y[0], f"{k + 1}  {STEPS[k][0]}", fontsize=9, va="top",
                    color=MUTED if c["state"] == "wait" else INK, weight="bold" if c["state"] == "run" else None)
            took = ""
            if c["t0"] is not None and c["state"] != "wait":
                took = clock((c["t1"] or time.time()) - c["t0"])
            ax.text(1, y[0], took, fontsize=8, color=MUTED, va="top", ha="right")
            y[0] -= L
            if c["text"]:
                ax.text(.1, y[0] + L * .1, clip(c["text"], 58), fontsize=8, va="top",
                        color={"fail": RED, "warn": ORANGE}.get(c["state"], MUTED))
                y[0] -= L * .9

        state = "running" if p.rc is None else ("finished with errors" if p.failed() or p.rc else "done")
        ax.text(0, y[0], state.upper(), fontsize=10, weight="bold", va="top",
                color={"running": "#2a78d6", "done": GREEN}.get(state, RED))
        ax.text(1, y[0], clock((p.t1 or time.time()) - p.t0), fontsize=10, va="top", ha="right", color=INK)
        y[0] -= L
        if p.rc is None and p.step is not None:
            where = (f"organoid {p.ids.index(p.org) + 1} of {len(p.ids)} ({p.org}) · " if p.org in p.ids else "")
            ax.text(0, y[0], f"{where}step {p.step + 1} of {len(STEPS)}", fontsize=8.5, va="top", color=MUTED)
        y[0] -= L * .9
        head("Organoids")
        for o in p.ids:
            st = p.org_state(o)
            icon, colour = ICON[st]
            ax.text(0, y[0], icon, fontsize=9, color=colour, va="top", weight="bold")
            ax.text(.06, y[0], o, fontsize=9, weight="bold", va="top", color=self.colour[o])
            ax.text(.26, y[0], clip(p.summary(o), 46), fontsize=8, va="top",
                    color={"fail": RED, "warn": ORANGE}.get(st, INK if st != "wait" else MUTED))
            y[0] -= L
        head("Progress")
        for k in (0, 1, 2):
            step(k, p.chip[k])
        org = p.shown if p.shown is not None else p.ids[0]
        ax.text(.06, y[0] - L * .1, f"organoid {org}", fontsize=8, va="top", weight="bold", color=self.colour[org])
        ax.plot([.06 + .03 * (len(org) + 9) * .55, 1], [y[0] - L * .45] * 2, color="#dde1e6", lw=.6)
        y[0] -= L * 1.05
        for k in PER_ORG:
            step(k, p.orgs[org][k])
        ax.plot([.06, 1], [y[0] + L * .05] * 2, color="#dde1e6", lw=.6)
        y[0] -= L * .3
        step(9, p.chip[9])
        for e in p.errors:
            ax.text(0, y[0], clip(e, 64), fontsize=8, va="top", color=RED); y[0] -= L

    def status(self, s, warn=False, title=None):
        """One line in the status bar: bold title (running step), then the message."""
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextToPath
        tp, w_in = TextToPath(), self.fig.get_figwidth()

        def width(t, **kw):                                      # figure fraction, dpi-independent
            return tp.get_text_width_height_descent(t, FontProperties(size=8.5, **kw), ismath=False)[0] / 72 / w_in

        self.msg_title.set_text(title or "")
        x = .01 + (width(title, weight="bold") * 1.06 + .008 if title else 0)    # slack for hinting
        s = s.replace("\n", " ")
        while s and x + width(s) * 1.06 > .99:                  # trim to one line
            s = s[:int(len(s) * min(.97, (.99 - x) / (width(s) * 1.06 or 1))) - 1].rstrip() + "…"
        self.msg.set_text(s); self.msg.xyann = (7 if title else 0, 0)
        for t in (self.msg_title, self.msg):
            t.set_color(RED if warn else INK)
        self.fig.canvas.draw_idle()

    def click(self, ev):
        """In rename mode, a click inside a region selects it."""
        if self.renaming != "pick" or ev.inaxes is not self.ax:
            return
        from matplotlib.path import Path as MPath
        hit = [k for k, r in enumerate(self.regions)
               if MPath(np.asarray(r["polygon"], float)).contains_point((ev.xdata, ev.ydata))]
        self.sel.set_active(True)
        if not hit:
            self.renaming = None; self.status("no region there; rename cancelled"); return
        self.renaming = hit[0]
        self.type_into(self.regions[hit[0]]["id"])
        self.status(f"edit the ID of {self.regions[hit[0]]['id']}, then Enter")

    def key(self, ev):
        if self.prog is not None:                                # analysis: only q
            if ev.key == "q":
                if self.prog.rc is None and not self.quit_armed:
                    self.quit_armed = True
                    return self.status("analysis running: q again to stop it and quit", warn=True)
                self.runner.stop()
                import matplotlib.pyplot as plt
                plt.close(self.fig)
            return
        if self.box.capturekeystrokes:
            return
        if ev.key != "q":
            self.quit_armed = False
        if ev.key == "u" and self.regions:
            gone = self.regions.pop()["id"]; self.redraw(); self.dirty = True
            self.status(f"removed {gone}")
        elif ev.key == "r" and self.regions:
            self.renaming = "pick"; self.sel.set_active(False)
            self.status("click inside the region to rename")
        elif ev.key == "s":
            f, err = save(self.d, self.out, self.u, self.names, self.regions)
            if err:
                self.status("not saved: " + err, warn=True)
            else:
                self.dirty = False; self.status(f"saved {f} and organoids.png")
                print("saved", f)
        elif ev.key == "q":
            if self.dirty and not self.quit_armed:
                self.quit_armed = True; self.status("unsaved changes: q again to quit without saving", warn=True)
            else:
                import matplotlib.pyplot as plt
                plt.close(self.fig)


def open_folder(p):
    """Show a folder in Finder / Explorer / the file manager."""
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
        elif os.name == "nt":
            os.startfile(str(p))                                 # noqa: S606
        else:
            subprocess.Popen(["xdg-open", str(p)])
    except OSError:
        print("results:", p)


def run_headless(d, f, root, ids):
    """Split + `mea run` without a window; prints each step as it changes -> exit code."""
    r, prog = Runner(d, f, root), Progress(ids)
    r.start()
    while prog.rc is None:
        ev = r.q.get()
        prog.apply(ev)
        kind, k, org, text, _ = ev
        if kind in ("start", "done", "warn", "fail") and k is not None:
            tag = f"[{org}] " if org else ""
            print(f"{tag}{k + 1:>2}/{len(STEPS)} {STEPS[k][0]:<21} {kind}{': ' + text if text else ''}", flush=True)
        elif kind == "fail":
            print("ERROR:", text)
    bad = prog.failed()
    print(f"{'finished with errors: ' + ', '.join(bad) if bad or prog.rc else 'done'} in "
          f"{clock(prog.t1 - prog.t0)}; results in {root / 'results'}")
    return 1 if bad or prog.rc else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Draw the organoids on a chip's sorted units.")
    ap.add_argument("sort_dir", help="sorter folder: metadata.csv, recording_data.csv, spike_*.npy")
    ap.add_argument("--regions", help="start from this organoids.json (default: SORT_DIR/organoids.json)")
    ap.add_argument("--out", help="where to write organoids.json/.png (default: SORT_DIR)")
    ap.add_argument("--results", help="analysis folder (default: MEA_FINAL/<prefix>/organoids for an archived "
                                      "sort, else <SORT_DIR>_organoids)")
    ap.add_argument("--save-only", action="store_true", help="no window: re-assign --regions and write")
    ap.add_argument("--run", action="store_true", help="no window: save, split and analyse each organoid")
    ap.add_argument("--config", help="project settings file for the analysis, as MEA_CONFIG in mea.env")
    a = ap.parse_args(argv)
    if a.config:
        if not Path(a.config).is_file():
            sys.exit(f"ERROR: no settings file at {a.config}")
        os.environ["MEA_CONFIG"] = str(Path(a.config).resolve())
    d = Path(a.sort_dir).resolve()
    need = [f for f in ("metadata.csv", "recording_data.csv", "spike_times.npy", "spike_clusters.npy")
            if not (d / f).exists()]
    if need:
        sys.exit(f"ERROR: {d} is not a finished sort (missing {', '.join(need)})")
    out = Path(a.out).resolve() if a.out else d
    start = Path(a.regions) if a.regions else d / "organoids.json"
    regions = ([{"id": str(o["id"]), "polygon": o["polygon"]} for o in json.loads(start.read_text())["organoids"]]
               if start.exists() else [])
    root = Path(a.results).resolve() if a.results else results_root(d)
    u, names = load_units(d)
    if a.save_only or a.run:
        import matplotlib
        matplotlib.use("Agg")
        f, err = save(d, out, u, names, regions)
        if err:
            sys.exit("ERROR: " + err)
        print("saved", f)
        return run_headless(d, f, root, [r["id"] for r in regions]) if a.run else 0
    import matplotlib.pyplot as plt
    app = App(d, out, u, names, regions, root)                 # noqa: F841  (keeps the widgets alive)
    plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
