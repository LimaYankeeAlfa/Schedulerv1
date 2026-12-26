from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest
from streamlit.testing.v1 import AppTest

from src import campus_3d as c3d
from src import campus_map as cmap
from src.generator import load_dataset


def _sample_schedule():
    bundle = load_dataset(Path(__file__).resolve().parent.parent / "data")
    return bundle.dirty_semesters[-1]


def test_build_campus_3d_scene_structure_and_json_serializable() -> None:
    sched = _sample_schedule()
    store = cmap.seed_default_campus_ops(sched)
    monday = date(2026, 3, 2)

    scene = c3d.build_campus_3d_scene(sched, store, monday, 8 * 60 + 30, dark_mode=False)

    # Strictly JSON serializable for Streamlit custom component transport
    encoded = json.dumps(scene)
    assert len(encoded) > 1000

    assert scene["semester_id"] == sched.semester_id
    assert scene["dark_mode"] is False
    assert scene["available_floors"] == [0, 1, 2]
    assert scene["summary"]["buildings"] == len(scene["buildings"]) >= 4
    assert scene["summary"]["classrooms"] == len(sched.rooms)
    assert scene["summary"]["facilities"] > 0
    assert len(scene["trees"]) >= 4

    for bldg in scene["buildings"]:
        f_nums = [fl["floor_number"] for fl in bldg["floors"]]
        assert f_nums == [0, 1, 2]
        gf = bldg["floors"][0]
        assert gf["short_label"] == "GF"
        assert any(r["is_facility"] for r in gf["rooms"])


def test_campus_3d_floor_slice_focus_dark_mode_and_role_privacy() -> None:
    sched = _sample_schedule()
    store = cmap.seed_default_campus_ops(sched)
    monday = date(2026, 3, 2)

    scene_admin = c3d.build_campus_3d_scene(
        sched, store, monday, 8 * 60 + 30,
        dark_mode=True,
        focus_building="Bldg-A",
        visible_floors=[1],
        explode_gap=0.5,
        role="Administrator",
    )
    assert scene_admin["dark_mode"] is True
    assert scene_admin["palette"]["ground_top"] == c3d.CAMPUS_3D_PALETTE["dark"]["ground_top"]
    assert scene_admin["focus_building"] == "Bldg-A"
    assert scene_admin["explode_gap"] == 0.5
    for bldg in scene_admin["buildings"]:
        assert [fl["floor_number"] for fl in bldg["floors"]] == [1]

    # Student role must not expose internal conflict alerts
    scene_student = c3d.build_campus_3d_scene(
        sched, store, monday, 8 * 60 + 30,
        role="Student",
    )
    assert scene_student["summary"]["conflicts"] == 0
    for bldg in scene_student["buildings"]:
        for fl in bldg["floors"]:
            for rm in fl["rooms"]:
                assert rm["has_conflict"] is False


def test_campus_3d_html_offline_security_and_controls() -> None:
    html_path = Path("src") / "components" / "campus_3d" / "index.html"
    assert html_path.exists()
    text = html_path.read_text(encoding="utf-8")

    # Zero external network dependencies (100% offline component)
    assert "https://" not in text
    assert "<script src=" not in text
    assert "<link " not in text

    # Security & interaction contracts
    assert "ev.source !== window.parent" in text
    assert "streamlit:componentReady" in text
    assert "streamlit:setComponentValue" in text
    assert "select_room" in text
    assert "c3d-explode-slider" in text
    assert "c3d-zoom-in" in text
    assert "c3d-zoom-out" in text
    assert "c3d-zoom-fit" in text
    for preset in ("aerial", "iso", "quad", "top"):
        assert f'data-preset="{preset}"' in text


def test_dashboard_campus_3d_view_apptest() -> None:
    dash_path = Path(__file__).resolve().parent.parent / "src" / "dashboard.py"
    at = AppTest.from_file(str(dash_path), default_timeout=45)
    at.run()
    assert len(at.exception) == 0

    at.radio(key="active_section").set_value("Campus Map").run()
    assert len(at.exception) == 0
    assert "3D Campus View" in list(at.radio(key="campus_map_mode").options)

    at.radio(key="campus_map_mode").set_value("3D Campus View").run()
    assert len(at.exception) == 0
    assert "c3d_focus_building" in at.session_state

    # Focus a specific building and slice floors
    at.selectbox(key="c3d_focus_building").set_value("Bldg-A").run()
    assert len(at.exception) == 0
    at.radio(key="c3d_floor_filter").set_value(0).run()
    assert len(at.exception) == 0
    at.radio(key="c3d_floor_filter").set_value("All Floors").run()
    assert len(at.exception) == 0

    # Verify clicking "Open in 2D Floor Plan" switches cleanly without StreamlitWidgetAlreadyInstantiatedError
    open_2d_btns = [b for b in at.button if b.key and b.key.startswith("c3d_open_2d_")]
    assert len(open_2d_btns) == 1
    open_2d_btns[0].click().run()
    assert len(at.exception) == 0
    assert at.session_state["campus_map_mode"] == "View Live Schedule"

    # Return to 3D Campus View and verify Dark Mode renders cleanly
    at.radio(key="campus_map_mode").set_value("3D Campus View").run()
    assert len(at.exception) == 0
    at.toggle(key="ui_dark_mode").set_value(True).run()
    assert len(at.exception) == 0


def test_campus_3d_js_runtime_survives_resize_before_render() -> None:
    """Prove the 3D component JS renders, orbits, explodes, and clicks even when ResizeObserver fires before streamlit:render."""
    node_exe = shutil.which("node")
    if not node_exe:
        pytest.skip("Node.js not available on PATH")

    html_path = Path(__file__).resolve().parent.parent / "src" / "components" / "campus_3d" / "index.html"
    html_text = html_path.read_text(encoding="utf-8")
    m = re.search(r"<script>([\s\S]*?)</script>", html_text)
    assert m is not None
    script_src = m.group(1)

    sched = _sample_schedule()
    store = cmap.seed_default_campus_ops(sched)
    scene_json = json.dumps(c3d.build_campus_3d_scene(sched, store, date(2026, 3, 2), 8 * 60 + 30))

    harness = r"""
const fs = require("fs");
const vm = require("vm");
const payload = JSON.parse(fs.readFileSync(0, "utf8"));

const listeners = { window: {} };
const posted = [];
const rafQueue = [];
let rafSeq = 0;
let drawCalls = 0;
let lastRoomPoint = null;

function makeEl(id, tag) {
  const el = {
    id: id || "",
    tagName: (tag || "DIV").toUpperCase(),
    value: "0",
    textContent: "",
    innerHTML: "",
    width: 960,
    height: 540,
    clientWidth: 960,
    clientHeight: 540,
    offsetWidth: 260,
    offsetHeight: 110,
    style: {},
    _attrs: {},
    _listeners: {},
    classList: {
      _s: new Set(),
      add(c) { this._s.add(c); },
      remove(c) { this._s.delete(c); },
      toggle(c, f) { if (f === undefined) { this._s.has(c) ? this._s.delete(c) : this._s.add(c); } else if (f) this._s.add(c); else this._s.delete(c); },
      contains(c) { return this._s.has(c); }
    },
    getAttribute(k) { return this._attrs[k] || null; },
    setAttribute(k, v) { this._attrs[k] = String(v); },
    getBoundingClientRect() { return { left: 0, top: 0, width: 960, height: 540 }; },
    addEventListener(ev, fn) { (this._listeners[ev] = this._listeners[ev] || []).push(fn); },
    dispatch(ev, obj) { (this._listeners[ev] || []).forEach(fn => fn(obj || {})); },
    focus() {},
    setPointerCapture() {},
    releasePointerCapture() {},
  };
  return el;
}

const byId = {};
[
  "c3d-root", "c3d-stage", "c3d-canvas", "c3d-tooltip", "c3d-meta-pill",
  "c3d-explode-slider", "c3d-explode-val", "c3d-zoom-pct", "c3d-cam-readout",
  "c3d-orbit-btn", "c3d-zoom-in", "c3d-zoom-out", "c3d-zoom-fit",
  "sw-empty", "sw-in-class", "sw-ending", "sw-conflict", "sw-locked", "sw-facility"
].forEach(id => { byId[id] = makeEl(id, id === "c3d-canvas" ? "CANVAS" : "DIV"); });

const presetBtns = ["aerial", "iso", "quad", "top"].map(p => {
  const b = makeEl("", "BUTTON");
  b.setAttribute("data-preset", p);
  return b;
});

const ctx = {
  setTransform() {},
  createLinearGradient() { return { addColorStop() {} }; },
  fillRect() { drawCalls += 1; },
  beginPath() { this._pts = []; },
  moveTo(x, y) { this._pts.push([x, y]); },
  lineTo(x, y) { this._pts.push([x, y]); },
  arcTo() {},
  arc() {},
  closePath() {},
  fill() { drawCalls += 1; },
  stroke() { drawCalls += 1; },
  save() {},
  restore() {},
  translate() {},
  rotate() {},
  clip() {},
  setLineDash() {},
  measureText(t) { return { width: String(t).length * 6.5 }; },
  fillText(t, x, y) {
    drawCalls += 1;
    if (/^[A-D](-?LAB|-?SM|[0-9])/.test(String(t))) {
      lastRoomPoint = { x, y, label: String(t) };
    }
  },
};
byId["c3d-canvas"].getContext = () => ctx;

const parentWin = { postMessage(msg) { posted.push(msg); } };
const resizeCallbacks = [];

const sandbox = {
  Math, Number, String, Boolean, Array, Object, Date, Set, JSON,
  console,
  setTimeout: (fn) => 1,
  clearTimeout: () => {},
  setInterval: () => 1,
  clearInterval: () => {},
  requestAnimationFrame(fn) {
    rafSeq += 1;
    rafQueue.push({ id: rafSeq, fn });
    return rafSeq;
  },
  cancelAnimationFrame() {},
  ResizeObserver: class {
    constructor(cb) { this.cb = cb; }
    observe() { resizeCallbacks.push(this.cb); this.cb(); }
  },
  document: {
    body: makeEl("body", "BODY"),
    getElementById: (id) => byId[id] || null,
    querySelectorAll: (sel) => sel.includes("data-preset") ? presetBtns : [],
  },
  window: {
    parent: parentWin,
    devicePixelRatio: 1,
    addEventListener(ev, fn) { (listeners.window[ev] = listeners.window[ev] || []).push(fn); },
  },
};
sandbox.globalThis = sandbox;

function flushRaf(steps) {
  for (let i = 0; i < (steps || 3); i++) {
    const batch = rafQueue.splice(0, rafQueue.length);
    if (!batch.length) break;
    batch.forEach(item => item.fn(100 + i * 16));
  }
}

vm.runInNewContext(payload.script, sandbox);

// Step 1: Flush rAF BEFORE streamlit:render arrives (simulates ResizeObserver firing before Streamlit sends scene!)
flushRaf(2);

// Step 2: Now deliver streamlit:render with the live 3D scene
(listeners.window.message || []).forEach(fn => fn({
  source: parentWin,
  data: { type: "streamlit:render", args: { scene: payload.scene } },
}));
flushRaf(4);

const callsAfterRender = drawCalls;
const yawBefore = byId["c3d-cam-readout"].textContent;

// Step 3: Drag-orbit on canvas
const cv = byId["c3d-canvas"];
cv.dispatch("pointerdown", { clientX: 400, clientY: 260, button: 0, shiftKey: false, pointerId: 1 });
cv.dispatch("pointermove", { clientX: 520, clientY: 220, button: 0, shiftKey: false, pointerId: 1 });
cv.dispatch("pointerup", { clientX: 520, clientY: 220, button: 0, shiftKey: false, pointerId: 1 });
flushRaf(3);
const yawAfterDrag = byId["c3d-cam-readout"].textContent;
const callsAfterDrag = drawCalls;

// Step 4: Explode slider input
byId["c3d-explode-slider"].value = "70";
byId["c3d-explode-slider"].dispatch("input", {});
flushRaf(2);
const callsAfterExplode = drawCalls;

// Step 5: Click a rendered room label point
if (lastRoomPoint) {
  cv.dispatch("pointerdown", { clientX: lastRoomPoint.x, clientY: lastRoomPoint.y, button: 0, shiftKey: false, pointerId: 2 });
  cv.dispatch("pointerup", { clientX: lastRoomPoint.x, clientY: lastRoomPoint.y, button: 0, shiftKey: false, pointerId: 2 });
}

const selectMsgs = posted.filter(m => m.type === "streamlit:setComponentValue" && m.value && m.value.action === "select_room");
process.stdout.write(JSON.stringify({
  callsAfterRender,
  callsAfterDrag,
  callsAfterExplode,
  yawBefore,
  yawAfterDrag,
  lastRoomPoint,
  selectCount: selectMsgs.length,
  readyCount: posted.filter(m => m.type === "streamlit:componentReady").length,
}));
"""
    proc = subprocess.run(
        [node_exe, "-e", harness],
        input=json.dumps({"script": script_src, "scene": json.loads(scene_json)}),
        text=True,
        capture_output=True,
        timeout=15,
        check=True,
    )
    res = json.loads(proc.stdout)
    assert res["readyCount"] >= 1
    assert res["callsAfterRender"] > 50, f"3D canvas failed to render after ResizeObserver-before-render race: {res}"
    assert res["callsAfterDrag"] > res["callsAfterRender"], f"Drag-to-orbit did not redraw canvas: {res}"
    assert res["yawAfterDrag"] != res["yawBefore"], f"Drag-to-orbit did not update camera yaw/tilt: {res}"
    assert res["callsAfterExplode"] > res["callsAfterDrag"], f"Explode slider did not redraw canvas: {res}"
    assert res["lastRoomPoint"] is not None, f"No room labels rendered on 3D canvas: {res}"
    assert res["selectCount"] >= 1, f"Clicking rendered 3D room did not emit select_room event: {res}"

