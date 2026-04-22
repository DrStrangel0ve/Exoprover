"""
Rover web dashboard — accessible from any browser on the local network.

  http://<pi-ip>:5000

Tabs:
  Camera  — live annotated MJPEG feed + sensor status panel
  Map     — Leaflet / OpenStreetMap showing live position, trail, and waypoint.
            Click anywhere on the map (or type lat/lon) to send the rover there.

Runs in a background daemon thread; never blocks the main rover loop.
The main loop calls dashboard.update() each iteration.

New HTTP endpoints:
  POST /set_target   {"lat": float, "lon": float}  — set nav waypoint
  POST /clear_target                                — cancel waypoint
  GET  /status                                      — JSON state
  GET  /video_feed                                  — MJPEG stream
"""

import json
import threading
import time

import cv2
from flask import Flask, Response, render_template_string, request, jsonify

from config import DASHBOARD_HOST, DASHBOARD_PORT

# ── Shared state (written by rover main loop, read by Flask threads) ──────────
_lock  = threading.Lock()
_state = {
    "frame_jpg":   None,
    "dist_cm":     -1.0,
    "action":      "STARTING",
    "llm_reason":  "waiting for first LLM response…",
    "pos_lat":     0.0,
    "pos_lon":     0.0,
    "heading":     0.0,
    "gps_fix":     False,
    "cells":       0,
    "nav_status":  "No waypoint set",
    "nav_arrived": False,
    "trail":       [],          # [[lat, lon], …] last 200 positions
    "target_lat":  None,
    "target_lon":  None,
}

# New waypoint set via map click — read once by main loop then cleared
_pending_target: dict | None = None


# ── Public API called from main loop ─────────────────────────────────────────

def update(
    frame_bgr,
    detections,
    dist_cm:     float,
    action:      str,
    llm_reason:  str,
    pos_lat:     float,
    pos_lon:     float,
    heading:     float,
    gps_fix:     bool,
    cells:       int,
    nav_status:  str,
    nav_arrived: bool,
    target:      tuple | None,
) -> None:
    """Thread-safe state update. Call once per main loop iteration."""
    annotated = _annotate(frame_bgr, detections, dist_cm, action)
    _, jpg_buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
    jpg_bytes  = jpg_buf.tobytes()

    with _lock:
        _state["frame_jpg"]   = jpg_bytes
        _state["dist_cm"]     = dist_cm
        _state["action"]      = action
        _state["llm_reason"]  = llm_reason
        _state["pos_lat"]     = pos_lat
        _state["pos_lon"]     = pos_lon
        _state["heading"]     = round(heading, 1)
        _state["gps_fix"]     = gps_fix
        _state["cells"]       = cells
        _state["nav_status"]  = nav_status
        _state["nav_arrived"] = nav_arrived
        _state["target_lat"]  = target[0] if target else None
        _state["target_lon"]  = target[1] if target else None

        trail = _state["trail"]
        trail.append([pos_lat, pos_lon])
        if len(trail) > 200:
            trail.pop(0)


def get_target() -> tuple[float, float] | None:
    """
    Called by main loop to consume a pending waypoint set from the map.
    Returns (lat, lon) once, then clears it.
    """
    global _pending_target
    with _lock:
        t = _pending_target
        _pending_target = None
    if t:
        return t["lat"], t["lon"]
    return None


def start() -> threading.Thread:
    """Start the Flask dashboard in a daemon thread. Returns the thread."""
    t = threading.Thread(target=_run_flask, daemon=True, name="dashboard")
    t.start()
    print(f"[Dashboard] http://{DASHBOARD_HOST}:{DASHBOARD_PORT}")
    return t


# ── Frame annotation ──────────────────────────────────────────────────────────

_ACTION_COLOR = {
    "FORWARD":    (0, 200,   0),
    "BACKWARD":   (0,   0, 200),
    "TURN_LEFT":  (0, 180, 255),
    "TURN_RIGHT": (0, 180, 255),
    "STOP":       (50,  50, 220),
    "STARTING":   (128, 128, 128),
}

_BOX_COLORS = [
    (255, 80,  80),  (80, 255,  80),  (80,  80, 255),
    (255, 200,  0),  (200,  0, 255),  (0,  200, 255),
]


def _annotate(frame_bgr, detections, dist_cm: float, action: str):
    import numpy as np
    if frame_bgr is None:
        frame_bgr = np.zeros((480, 640, 3), dtype="uint8")

    out = frame_bgr.copy()
    h, w = out.shape[:2]

    for i, det in enumerate(detections):
        color = _BOX_COLORS[i % len(_BOX_COLORS)]
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{det.label} {det.confidence:.2f}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - lh - 6), (x1 + lw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    a_color = _ACTION_COLOR.get(action, (180, 180, 180))
    cv2.rectangle(out, (0, h - 30), (w, h), (0, 0, 0), -1)
    cv2.putText(out, f"  {action}", (4, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, a_color, 2, cv2.LINE_AA)

    dist_text  = f"SONAR: {dist_cm:.1f} cm" if dist_cm >= 0 else "SONAR: ---"
    dist_color = (0, 200, 0) if dist_cm > 40 else (0, 100, 255) if dist_cm > 20 else (0, 0, 220)
    cv2.rectangle(out, (w - 180, 6), (w - 6, 30), (0, 0, 0), -1)
    cv2.putText(out, dist_text, (w - 176, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, dist_color, 1, cv2.LINE_AA)
    return out


# ── Flask app ─────────────────────────────────────────────────────────────────

_app = Flask(__name__)

_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Rover Dashboard</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#111;color:#eee;font-family:monospace;height:100vh;display:flex;flex-direction:column;overflow:hidden}
header{padding:7px 14px;background:#0a0a0a;border-bottom:1px solid #222;display:flex;align-items:center;gap:14px;flex-shrink:0}
header h1{color:#0af;font-size:1.05em;white-space:nowrap}
.tabs{display:flex;gap:3px}
.tab{padding:4px 13px;background:#1e1e1e;border:1px solid #333;border-radius:4px 4px 0 0;cursor:pointer;font-size:.82em;color:#aaa}
.tab.active{background:#222;color:#fff;border-bottom-color:#222}
.pane{flex:1;display:none;overflow:hidden;min-height:0}
.pane.active{display:flex}

/* Camera pane */
#pane-camera{gap:8px;padding:8px}
#feed-wrap{flex:1;min-width:0;display:flex;align-items:flex-start}
#feed{width:100%;border-radius:4px;border:2px solid #2a2a2a;display:block}
.sidebar{width:280px;flex-shrink:0;display:flex;flex-direction:column;gap:7px;overflow-y:auto}
.panel{background:#1a1a1a;border-radius:5px;padding:9px}
.lbl{color:#666;font-size:.75em;margin-bottom:2px}
.aval{font-size:1.2em;font-weight:bold;text-align:center;padding:3px 0}
.rsn{font-size:.76em;color:#999;word-break:break-word;min-height:32px}
.row{display:flex;justify-content:space-between;margin-top:4px;font-size:.82em}
.row .k{color:#666}.row .v{font-weight:bold}
#distbar{width:100%;height:11px;background:#2a2a2a;border-radius:3px;overflow:hidden;margin:3px 0 1px}
#distfill{height:100%;background:#0a0;transition:width .3s,background .3s}

/* Map pane */
#pane-map{flex-direction:column}
#map-bar{padding:7px 11px;background:#141414;border-bottom:1px solid #222;display:flex;flex-wrap:wrap;gap:7px;align-items:center;font-size:.8em;flex-shrink:0}
#map-bar input{background:#1e1e1e;border:1px solid #444;color:#eee;padding:4px 7px;border-radius:4px;width:125px}
#map-bar button{padding:4px 11px;border-radius:4px;border:none;cursor:pointer;font-size:.8em}
#btn-go{background:#0a6;color:#fff}#btn-clr{background:#444;color:#ddd}
#nav-txt{color:#7cf;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#map{flex:1;min-height:0}
</style>
</head>
<body>
<header>
  <h1>&#x1F916; Rover</h1>
  <div class="tabs">
    <div class="tab active" onclick="sw('camera',this)">Camera</div>
    <div class="tab"        onclick="sw('map',this)">Map</div>
  </div>
</header>

<!-- Camera pane -->
<div id="pane-camera" class="pane active">
  <div id="feed-wrap"><img id="feed" src="/video_feed" alt="live feed"></div>
  <div class="sidebar">
    <div class="panel">
      <div class="lbl">Action</div>
      <div class="aval" id="action">—</div>
      <div class="lbl" style="margin-top:5px">LLM Reasoning</div>
      <div class="rsn" id="reason">—</div>
    </div>
    <div class="panel">
      <div class="lbl">Ultrasonic</div>
      <div id="distbar"><div id="distfill" style="width:0%"></div></div>
      <div style="display:flex;justify-content:space-between;font-size:.8em">
        <b id="dval">—</b><span id="dnote" style="color:#777"></span>
      </div>
      <div class="row"><span class="k">GPS</span><span class="v" id="gfix">—</span></div>
      <div class="row"><span class="k">Lat/Lon</span><span class="v" id="ll">—</span></div>
      <div class="row"><span class="k">Heading</span><span class="v" id="hdg">—</span></div>
      <div class="row"><span class="k">Cells</span><span class="v" id="cells">—</span></div>
    </div>
    <div class="panel">
      <div class="lbl">Navigation</div>
      <div id="navcam" style="font-size:.78em;color:#7cf;margin-top:3px">—</div>
    </div>
  </div>
</div>

<!-- Map pane -->
<div id="pane-map" class="pane">
  <div id="map-bar">
    <span style="color:#777">Target:</span>
    <input id="ilat" type="number" step="any" placeholder="Latitude">
    <input id="ilon" type="number" step="any" placeholder="Longitude">
    <button id="btn-go"  onclick="goInputs()">Go</button>
    <button id="btn-clr" onclick="clrTarget()">Clear</button>
    <span id="nav-txt">No waypoint set</span>
  </div>
  <div id="map"></div>
</div>

<script>
// Tab switching
function sw(name,el){
  document.querySelectorAll('.pane').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
  document.getElementById('pane-'+name).classList.add('active');
  el.classList.add('active');
  if(name==='map') setTimeout(()=>MAP.invalidateSize(),60);
}

// Leaflet
const MAP = L.map('map').setView([0,0],2);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{
  attribution:'© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
  maxZoom:19
}).addTo(MAP);

const roverIcon = L.divIcon({
  className:'',
  html:'<div id="rarrow" style="width:28px;height:28px;transform-origin:center">'
      +'<svg viewBox="0 0 24 24" width="28" height="28">'
      +'<polygon points="12,2 20,20 12,16 4,20" fill="#0af" stroke="#fff" stroke-width="1"/>'
      +'</svg></div>',
  iconSize:[28,28],iconAnchor:[14,14]
});
const roverMk = L.marker([0,0],{icon:roverIcon,zIndexOffset:1000}).addTo(MAP);
const trailPL = L.polyline([],{color:'#0af',weight:2,opacity:.55}).addTo(MAP);

const tgtIcon = L.divIcon({
  className:'',
  html:'<div style="font-size:22px;line-height:1;margin:-11px 0 0 -6px">🎯</div>',
  iconSize:[24,24],iconAnchor:[6,22]
});
let tgtMk = null;
let centred = false;

MAP.on('click',e=>{
  const {lat,lng}=e.latlng;
  document.getElementById('ilat').value=lat.toFixed(6);
  document.getElementById('ilon').value=lng.toFixed(6);
  sendTarget(lat,lng);
});

function goInputs(){
  const la=parseFloat(document.getElementById('ilat').value);
  const lo=parseFloat(document.getElementById('ilon').value);
  if(isNaN(la)||isNaN(lo)){alert('Enter valid lat/lon');return;}
  sendTarget(la,lo);
}

function sendTarget(lat,lon){
  fetch('/set_target',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({lat,lon})});
  setTgtMarker(lat,lon);
}

function clrTarget(){
  fetch('/clear_target',{method:'POST'});
  if(tgtMk){MAP.removeLayer(tgtMk);tgtMk=null;}
  document.getElementById('nav-txt').textContent='No waypoint set';
}

function setTgtMarker(lat,lon){
  if(tgtMk) MAP.removeLayer(tgtMk);
  tgtMk=L.marker([lat,lon],{icon:tgtIcon})
    .bindPopup(`Target<br>${lat.toFixed(5)}, ${lon.toFixed(5)}`)
    .addTo(MAP);
}

// Polling
const AC={FORWARD:'#0f0',BACKWARD:'#f44',TURN_LEFT:'#4cf',TURN_RIGHT:'#4cf',STOP:'#fa0',STARTING:'#888'};

async function poll(){
  try{
    const d=await(await fetch('/status')).json();

    // Camera pane
    const ae=document.getElementById('action');
    ae.textContent=d.action||'—'; ae.style.color=AC[d.action]||'#eee';
    document.getElementById('reason').textContent=d.llm_reason||'—';

    const cm=parseFloat(d.dist_cm);
    const pct=cm<0?0:Math.min(100,cm/200*100);
    const fill=document.getElementById('distfill');
    fill.style.width=pct+'%';
    fill.style.background=cm<0?'#444':cm<20?'#d00':cm<40?'#c80':'#0a0';
    document.getElementById('dval').textContent=cm<0?'No signal':cm.toFixed(1)+' cm';
    document.getElementById('dnote').textContent=cm<0?'':cm<20?'⚠ STOP':cm<40?'⚠ Slowing':'Clear';

    const fe=document.getElementById('gfix');
    fe.textContent=d.gps_fix?'✔ GPS fix':'◌ Dead-reckoning';
    fe.style.color=d.gps_fix?'#0f0':'#fa0';
    document.getElementById('ll').textContent=`${d.pos_lat.toFixed(5)}, ${d.pos_lon.toFixed(5)}`;
    document.getElementById('hdg').textContent=d.heading+'°';
    document.getElementById('cells').textContent=d.cells;
    document.getElementById('navcam').textContent=d.nav_arrived?'✔ Arrived!':(d.nav_status||'—');

    // Map pane
    const pos=[d.pos_lat,d.pos_lon];
    roverMk.setLatLng(pos);
    const arr=document.getElementById('rarrow');
    if(arr) arr.style.transform=`rotate(${d.heading}deg)`;
    if(d.trail&&d.trail.length) trailPL.setLatLngs(d.trail);
    if(!centred&&(d.pos_lat!==0||d.pos_lon!==0)){MAP.setView(pos,17);centred=true;}

    // Sync target marker
    if(d.target_lat!=null&&!tgtMk) setTgtMarker(d.target_lat,d.target_lon);
    if(d.target_lat==null&&tgtMk){MAP.removeLayer(tgtMk);tgtMk=null;}

    const ntxt=document.getElementById('nav-txt');
    ntxt.textContent=d.nav_arrived?'✔ Arrived!':(d.nav_status||'No waypoint set');
    ntxt.style.color=d.nav_arrived?'#0f0':'#7cf';

  }catch(_){}
  setTimeout(poll,500);
}
poll();
</script>
</body>
</html>
"""


@_app.route("/")
def index():
    return render_template_string(_HTML)


@_app.route("/video_feed")
def video_feed():
    return Response(_mjpeg_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@_app.route("/status")
def status():
    with _lock:
        data = {k: v for k, v in _state.items() if k != "frame_jpg"}
    return jsonify(data)


@_app.route("/set_target", methods=["POST"])
def set_target():
    global _pending_target
    body = request.get_json(force=True, silent=True) or {}
    try:
        lat = float(body["lat"])
        lon = float(body["lon"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "lat and lon required as numbers"}), 400
    with _lock:
        _pending_target      = {"lat": lat, "lon": lon}
        _state["target_lat"] = lat
        _state["target_lon"] = lon
    print(f"[Dashboard] Waypoint set: ({lat:.6f}, {lon:.6f})")
    return jsonify({"status": "ok", "lat": lat, "lon": lon})


@_app.route("/clear_target", methods=["POST"])
def clear_target():
    global _pending_target
    with _lock:
        _pending_target      = None
        _state["target_lat"] = None
        _state["target_lon"] = None
        _state["nav_status"] = "No waypoint set"
    return jsonify({"status": "ok"})


def _mjpeg_stream():
    while True:
        with _lock:
            jpg = _state["frame_jpg"]
        if jpg is None:
            time.sleep(0.05)
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        time.sleep(1 / 20)


def _run_flask():
    import logging
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    _app.run(host=DASHBOARD_HOST, port=DASHBOARD_PORT, threaded=True)
