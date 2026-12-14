"use strict";
const PHOTOS = window.PHOTOS || [];
const COLOURS = ["#ffd60a", "#ff3b30", "#3b82f6"];
const LEVEL_COLOURS = ["#2ecc71", "#ffd60a", "#ff8a0d", "#dc1433"];
const LEVEL_NAMES = ["easy", "moderate", "hard", "severe"];
const HAZARDS = [["rocks", "#ff453a"], ["shade", "#7d7aff"], ["snow", "#ffffff"], ["plants", "#32d74b"]];
const levelOf = score => score < 0.25 ? 0 : score < 0.5 ? 1 : score < 0.75 ? 2 : 3;
const cache = new Map();
const waiting = new Map();
const byId = new Map(PHOTOS.map((p, i) => [p.id, i]));
const $ = id => document.getElementById(id);
const rad = d => d * Math.PI / 180;
const deg = r => r * 180 / Math.PI;
let current = Math.max(0, PHOTOS.findIndex(p => p.good));
let poseMode = "best";
let colourMode = "difficulty";
let showing = null;
let timer = null;
let snowWalk = null;
let photoRender = 0;
let map = null;
let marker = null;

window.rotationOf = pose => rotation(pose);

window.TG = { region(n, data) { View3D.receive(n, data); }, add(id, data) { cache.set(id, data); (waiting.get(id) || []).forEach(f => f(data)); waiting.delete(id); } };

function load(id) {
  if (cache.has(id)) return Promise.resolve(cache.get(id));
  return new Promise((resolve, reject) => {
    if (!waiting.has(id)) {
      waiting.set(id, []);
      const s = document.createElement("script");
      s.src = "data/" + id + ".js";
      s.onerror = () => reject(new Error("missing data"));
      document.body.appendChild(s);
    }
    waiting.get(id).push(resolve);
  });
}

const uploads = new Map();

function picture(id) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = reject;
    im.src = uploads.get(id) || "photos/" + id + ".jpg";
  });
}

function rotation(pose) {
  const [y, p, r] = pose.map(rad);
  const f = [Math.sin(y) * Math.cos(p), Math.cos(y) * Math.cos(p), Math.sin(p)];
  const right = [Math.cos(y), -Math.sin(y), 0];
  const down = [f[1] * right[2] - f[2] * right[1], f[2] * right[0] - f[0] * right[2], f[0] * right[1] - f[1] * right[0]];
  const c = Math.cos(r), s = Math.sin(r);
  return [right.map((v, i) => c * v + s * down[i]), right.map((v, i) => -s * v + c * down[i]), f];
}

function direction(az, el) {
  return [Math.sin(az) * Math.cos(el), Math.cos(az) * Math.cos(el), Math.sin(el)];
}

function projector(cam, pose, width) {
  const R = rotation(pose.slice(0, 3));
  const f = cam.f * (pose[3] || 1);
  const k = width / cam.w;
  return (az, el) => {
    const d = direction(az, el);
    const X = R.map(row => row[0] * d[0] + row[1] * d[1] + row[2] * d[2]);
    if (X[2] < 0.25) return null;
    const x = X[0] / X[2], y = X[1] / X[2];
    const r2 = x * x + y * y;
    if (r2 > 1.5) return null;
    const g = (1 + cam.k1 * r2 + cam.k2 * r2 * r2) * f;
    return [(x * g + cam.cx) * k, (y * g + cam.cy) * k];
  };
}

function stroke(ctx, points, colour, width) {
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  for (const [style, w] of [["rgba(0,0,0,0.65)", width + 3], [colour, width]]) {
    ctx.strokeStyle = style;
    ctx.lineWidth = w;
    ctx.beginPath();
    let pen = false;
    for (const q of points) {
      if (!q) { pen = false; continue; }
      if (pen) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]);
      pen = true;
    }
    ctx.stroke();
  }
}

function startSnowWalk(photoId) {
  snowWalk = { anchor: photoId, requests: new Map() };
  snowFlags(snowWalk, photoId);
}

function snowFlags(walk, photoId) {
  if (!walk) return Promise.resolve(null);
  if (!walk.requests.has(photoId)) {
    const request = fetch("api/snow", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ start_photo_id: walk.anchor, view_photo_id: photoId }),
    }).then(async response => {
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Snow lookup failed.");
      return result.snow;
    }).catch(error => {
      console.warn(error.message);
      return null;
    });
    walk.requests.set(photoId, request);
  }
  return walk.requests.get(photoId);
}

function drawSnow(ctx, trails, flags, project, width) {
  if (!Array.isArray(flags) || flags.length !== trails.length) return;
  trails.forEach(([, path], runIndex) => {
    const values = flags[runIndex];
    if (!Array.isArray(values) || values.length * 2 !== path.length) return;
    const points = values.map((_, i) => project(rad(path[2 * i] / 1000), rad(path[2 * i + 1] / 1000)));
    for (let i = 0; i + 1 < points.length; i++) {
      const a = points[i], b = points[i + 1];
      if (!a || !b) continue;
      const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      if (values[i] === 1) stroke(ctx, [a, mid], "#80dfff", width);
      if (values[i + 1] === 1) stroke(ctx, [mid, b], "#80dfff", width);
    }
  });
}

function horizonLine(data, project) {
  const out = [];
  const step = rad(360 / data.horizon.length);
  for (let i = 0; i <= data.horizon.length; i++) {
    out.push(project(i * step, rad(data.horizon[i % data.horizon.length] / 1000)));
  }
  return out;
}

function drawPeaks(ctx, data, project, width, height) {
  const used = [];
  const shownWidth = ctx.canvas.clientWidth || width;
  const size = Math.max(width / 62, 11 * width / shownWidth);
  const line = size * 1.35;
  ctx.font = "600 " + size + "px system-ui";
  let shown = 0;
  const limit = shownWidth < 600 ? 5 : 8;
  for (const [name, az, el, , h] of data.peaks) {
    const q = project(rad(az / 1000), rad(el / 1000));
    if (!q || q[0] < 0 || q[0] > width || q[1] < 0 || q[1] > height) continue;
    const text = shownWidth < 600 ? name : name + " " + h + " m";
    const w = ctx.measureText(text).width + size * 0.7;
    const x = Math.min(Math.max(q[0] - w / 2, 2), width - w - 2);
    const overlaps = y => used.some(u => x < u[0] + u[2] && x + w > u[0] && Math.abs(y - u[1]) < line);
    let y = Math.max(q[1] - 2 * line, line);
    while (overlaps(y) && y > line) y -= line;
    if (overlaps(y)) continue;
    used.push([x, y, w]);
    ctx.strokeStyle = "rgba(255,255,255,0.8)";
    ctx.lineWidth = Math.max(1, size / 14);
    ctx.beginPath(); ctx.moveTo(q[0], q[1]); ctx.lineTo(q[0], y + size * 0.3); ctx.stroke();
    ctx.fillStyle = "rgba(0,0,0,0.65)";
    ctx.fillRect(x, y - size, w, line);
    ctx.fillStyle = "#fff";
    ctx.fillText(text, x + size * 0.35, y);
    ctx.beginPath(); ctx.arc(q[0], q[1], Math.max(3, size / 5), 0, 7); ctx.fill();
    if (++shown >= limit) break;
  }
}

function drawHazards(ctx, surface, width) {
  if (!surface || !surface.found) return;
  const k = ctx.canvas.width / width;
  const size = Math.max(12, 11 * ctx.canvas.width / (ctx.canvas.clientWidth || ctx.canvas.width));
  const level = levelOf(surface.score);
  ctx.beginPath();
  surface.outline.forEach(([y, a], i) => i ? ctx.lineTo(a * k, y * k) : ctx.moveTo(a * k, y * k));
  surface.outline.slice().reverse().forEach(([y, , b]) => ctx.lineTo(b * k, y * k));
  ctx.closePath();
  ctx.fillStyle = LEVEL_COLOURS[level] + "40";
  ctx.fill();
  ctx.lineWidth = Math.max(2, size / 6);
  ctx.strokeStyle = LEVEL_COLOURS[level];
  ctx.stroke();
  ctx.font = "700 " + size + "px system-ui";
  for (const [name, colour] of HAZARDS) {
    for (const [x0, y0, x1, y1] of surface[name]) {
      ctx.strokeStyle = colour;
      ctx.strokeRect(x0 * k, y0 * k, (x1 - x0) * k, (y1 - y0) * k);
      ctx.fillStyle = colour;
      const w = ctx.measureText(name).width + 8;
      ctx.fillRect(x0 * k, y0 * k - size * 1.2, w, size * 1.2);
      ctx.fillStyle = name === "snow" || name === "plants" ? "#000" : "#fff";
      ctx.fillText(name, x0 * k + 4, y0 * k - size * 0.25);
    }
  }
}

function describe(surface) {
  if (!surface || !surface.found) return "No clear path found in this photo.";
  const seen = HAZARDS.filter(([name]) => surface[name].length).map(([name]) => name);
  if (surface.rough > 0.4) seen.unshift("rough ground");
  if (surface.narrow) seen.push("narrow path");
  return "Path in this photo: " + LEVEL_NAMES[levelOf(surface.score)] + (seen.length ? " (" + seen.join(", ") + ")" : "") + ". Experimental estimate.";
}

function legend() {
  const official = colourMode === "official" && !showing.meta.regional;
  const items = official ? [["#ffd60a", "hiking"], ["#ff3b30", "mountain"], ["#3b82f6", "alpine"]] : LEVEL_NAMES.map((n, i) => [LEVEL_COLOURS[i], n]);
  $("legend").innerHTML = items.map(([c, n]) => '<i style="background:' + c + '"></i> ' + n).join(" ");
}

function drawTimeline() {
  const strip = $("timeline");
  const members = PHOTOS.map((p, i) => i).filter(i => PHOTOS[i].seq === PHOTOS[current].seq);
  strip.hidden = members.length < 2;
  strip.width = Math.round(strip.clientWidth * devicePixelRatio) || 300;
  strip.height = Math.round(18 * devicePixelRatio);
  const ctx = strip.getContext("2d");
  const w = strip.width / members.length;
  members.forEach((i, n) => {
    const level = PHOTOS[i].level;
    ctx.fillStyle = level === null || level === undefined ? "#44524b" : LEVEL_COLOURS[levelOf(level)];
    ctx.fillRect(n * w, 0, Math.ceil(w), strip.height);
    if (i === current) { ctx.fillStyle = "#fff"; ctx.fillRect(n * w, 0, Math.max(3 * devicePixelRatio, w), strip.height); }
  });
  strip.onclick = e => {
    const box = strip.getBoundingClientRect();
    show(members[Math.min(members.length - 1, Math.floor((e.clientX - box.left) / box.width * members.length))]);
  };
}

async function show(index) {
  if (!PHOTOS.length) return;
  const render = ++photoRender;
  current = (index + PHOTOS.length) % PHOTOS.length;
  const meta = PHOTOS[current];
  const [data, im] = await Promise.all([load(meta.id), picture(meta.id)]);
  if (render !== photoRender) return;
  const canvas = $("canvas");
  canvas.width = im.naturalWidth;
  canvas.height = im.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(im, 0, 0);
  showing = { meta, data, image: im, lat: meta.lat, lon: meta.lon };
  document.querySelector('[data-colour="official"]').disabled = !!meta.regional;
  updateMap(meta);
  legend();
  $("surface").textContent = describe(data.surface);
  drawTimeline();
  if ($("hazards").checked) drawHazards(ctx, data.surface, data.camera.w);
  const pose = poseMode === "compass" ? data.compass : (data.best || data.compass);
  const badge = $("badge");
  badge.textContent = meta.source === "skyline" ? "matched to skyline" : meta.source === "walk" ? "carried from walk" : "no reliable match";
  badge.className = meta.source === "none" ? "low" : "good";
  if (!pose) return;
  const project = projector(data.camera, pose, canvas.width);
  const scale = canvas.width / 960;
  if ($("ridge").checked) stroke(ctx, horizonLine(data, project), "#ff4fd8", 2 * scale);
  if ($("trails").checked) {
    for (const [kind, path, scores] of data.trails) {
      const pts = [];
      for (let i = 0; i < path.length; i += 2) pts.push(project(rad(path[i] / 1000), rad(path[i + 1] / 1000)));
      if ((colourMode === "official" && !meta.regional) || !scores) {
        stroke(ctx, pts, COLOURS[kind], 4 * scale);
        continue;
      }
      let start = 0;
      for (let i = 1; i <= pts.length; i++) {
        if (i === pts.length || levelOf(scores[i] / 100) !== levelOf(scores[start] / 100)) {
          stroke(ctx, pts.slice(start, i + 1), LEVEL_COLOURS[levelOf(scores[start] / 100)], 4 * scale);
          start = i;
        }
      }
    }
  }
  if ($("found").checked && data.points) {
    ctx.fillStyle = "#39ff88";
    const k = canvas.width / data.camera.w;
    for (const [x, y] of data.points) ctx.fillRect(x * k - 2, y * k - 2, 4, 4);
  }
  if ($("peaks").checked) drawPeaks(ctx, data, project, canvas.width, canvas.height);
  if ($("snow").checked && $("trails").checked) {
  const walk = snowWalk;
  const request = walk ?? { anchor: meta.id, requests: new Map() };

  snowFlags(request, meta.id).then(flags => {
    if (
      render === photoRender &&
      snowWalk === walk &&
      $("snow").checked &&
      $("trails").checked
    ) {
      drawSnow(ctx, data.trails, flags, project, 3 * scale);
    }
  });
  }
  const turn = data.compass && data.best ? ((data.best[0] - data.compass[0] + 540) % 360) - 180 : null;
  $("info").textContent = (String(meta.id).startsWith("upload") ? "Your photo. Heading " : "Photo " + meta.id + ". Heading ") + ((pose[0] + 360) % 360).toFixed(0) + "°" +
    (turn === null || meta.source === "none" ? "" : ", " + Math.abs(turn).toFixed(1) + "° from the phone compass") + ".";
}

function openTab(name) {
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("on", t.id === name));
  document.querySelectorAll("nav button").forEach(b => b.classList.toggle("on", b.dataset.tab === name));
  if (name !== "view") stopWalk();
  if (name === "view") show(current);
  if (name === "terrain") open3d();
  if (name === "label") showLabel(labelIndex);
  if (name === "map" && map) map.invalidateSize();
}

function stopWalk() {
  clearInterval(timer);
  timer = null;
  snowWalk = null;
  $("play").textContent = "Walk";
}

function neighbour(step) {
  if (!PHOTOS.length) return 0;
  const seq = PHOTOS[current].seq;
  let i = current + step;
  if (!PHOTOS[i] || PHOTOS[i].seq !== seq) i = PHOTOS.findIndex(p => p.seq === seq);
  return i;
}

let swissMap, worldMap;

function startMap() {
  if (!window.L) { $("leaflet").textContent = "Map needs a network connection. Use the Photo tab."; return; }
  const first = PHOTOS[current] || { lat: 46.1, lon: 7.9 };
  map = L.map("leaflet").setView([first.lat, first.lon], 12);
  swissMap = L.layerGroup([
    L.tileLayer("https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.pixelkarte-farbe/default/current/3857/{z}/{x}/{y}.jpeg", { maxZoom: 18, attribution: "&copy; swisstopo" }),
    L.tileLayer("https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swisstlm3d-wanderwege/default/current/3857/{z}/{x}/{y}.png", { maxZoom: 18, opacity: 0.7 })
  ]).addTo(map);
  worldMap = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors' });
  const renderer = L.canvas({ padding: 0.3 });
  PHOTOS.forEach((p, i) => {
    L.circleMarker([p.lat, p.lon], { renderer, radius: 7, weight: 1, color: "#000", fillOpacity: 0.9, fillColor: p.source === "skyline" ? "#2ecc71" : p.source === "walk" ? "#5ac8fa" : "#9aa5a0" })
      .on("click", () => { current = i; openTab("view"); }).addTo(map);
  });
  marker = L.circleMarker([first.lat, first.lon], { radius: 12, color: "#fff", weight: 3, fill: false }).addTo(map);
}

function updateMap(meta) {
  if (!map) return;
  const layer = meta.regional ? worldMap : swissMap;
  if (!map.hasLayer(layer)) {
    map.removeLayer(meta.regional ? swissMap : worldMap);
    layer.addTo(map);
    map.setView([meta.lat, meta.lon], 12);
  } else if (!map.getBounds().contains([meta.lat, meta.lon])) {
    map.panTo([meta.lat, meta.lon]);
  }
  marker.setLatLng([meta.lat, meta.lon]);
}

let ready3d = false;
let routeLevels = null;
let routePhotos = [];

async function open3d() {
  if (!PHOTOS.length) return;
  if (!ready3d) {
    ready3d = View3D.setup($("gl"), $("names"));
    View3D.state.onframe = onFrame3d;
    if (!ready3d) { $("hint").textContent = "This browser cannot show 3D (WebGL 2 is missing)."; return; }
  }
  if (!showing || showing.meta.id !== PHOTOS[current].id) {
    const meta = PHOTOS[current];
    const [data, image] = await Promise.all([load(meta.id), picture(meta.id)]);
    showing = { meta, data, image, lat: meta.lat, lon: meta.lon };
  }
  routeLevels = null;
  $("passing").hidden = true;
  $("recolour").disabled = !!showing.meta.regional;
  if (showing.meta.regional) View3D.setMode("difficulty");
  await View3D.show(showing.lat, showing.lon, PHOTOS, showing);
  updateTerrainSnow();
  drawProfile(0);
}

function routeScore(f) {
  return routeLevels[Math.min(routeLevels.length - 1, Math.floor(f * routeLevels.length))];
}

function pointAt(walk, s) {
  let i = 1;
  while (i < walk.length.length - 1 && walk.length[i] < s) i++;
  const f = (s - walk.length[i - 1]) / Math.max(walk.length[i] - walk.length[i - 1], 1e-6);
  return [0, 1].map(k => walk.points[i - 1][k] + (walk.points[i][k] - walk.points[i - 1][k]) * f);
}

function drawProfile(progress) {
  const strip = $("profile");
  strip.width = Math.round(strip.clientWidth * devicePixelRatio) || 300;
  strip.height = Math.round(52 * devicePixelRatio);
  const ctx = strip.getContext("2d");
  const walk = View3D.state.walk;
  const mini = $("mini");
  const map2d = mini.getContext("2d");
  map2d.clearRect(0, 0, mini.width, mini.height);
  mini.hidden = !walk || !routeLevels;
  if (!walk || !routeLevels) { $("stats").textContent = ""; return; }
  const count = 160;
  const heights = [], spots = [];
  for (let i = 0; i <= count; i++) {
    const q = pointAt(walk, walk.total * i / count);
    spots.push(q);
    heights.push(View3D.height(q[0], q[1]));
  }
  const low = Math.min(...heights), high = Math.max(...heights, low + 1);
  const xs = spots.map(q => q[0]), ys = spots.map(q => q[1]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 100) * 1.2;
  const mx = q => [mini.width * (0.5 + (q[0] - cx) / span), mini.height * (0.5 - (q[1] - cy) / span)];
  for (let i = 0; i < count; i++) {
    const score = routeScore(i / count);
    const colour = score < 0 ? "#8a9a92" : LEVEL_COLOURS[levelOf(score / 100)];
    const x0 = i / count * strip.width, x1 = (i + 1) / count * strip.width;
    const y0 = strip.height * (0.95 - 0.8 * (heights[i] - low) / (high - low)), y1 = strip.height * (0.95 - 0.8 * (heights[i + 1] - low) / (high - low));
    ctx.fillStyle = colour + "99";
    ctx.beginPath(); ctx.moveTo(x0, strip.height); ctx.lineTo(x0, y0); ctx.lineTo(x1 + 1, y1); ctx.lineTo(x1 + 1, strip.height); ctx.fill();
    map2d.strokeStyle = colour; map2d.lineWidth = 6; map2d.lineCap = "round";
    map2d.beginPath(); map2d.moveTo(...mx(spots[i])); map2d.lineTo(...mx(spots[i + 1])); map2d.stroke();
  }
  ctx.fillStyle = "#fff";
  ctx.fillRect(progress * strip.width - 2, 0, 4, strip.height);
  const here = pointAt(walk, walk.total * progress);
  map2d.fillStyle = "#fff"; map2d.beginPath(); map2d.arc(...mx(here), 7, 0, 7); map2d.fill();
  const a = pointAt(walk, Math.max(0, walk.total * progress - 20)), b = pointAt(walk, Math.min(walk.total, walk.total * progress + 20));
  const run = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  const grade = 100 * (View3D.height(b[0], b[1]) - View3D.height(a[0], a[1])) / run;
  const score = routeScore(Math.min(progress, 0.999));
  $("stats").textContent = (walk.total * progress / 1000).toFixed(2) + " of " + (walk.total / 1000).toFixed(2) + " km · " + Math.round(View3D.height(here[0], here[1])) + " m · slope " + (grade >= 0 ? "+" : "") + grade.toFixed(0) + "% · " + (score < 0 ? "no estimate" : LEVEL_NAMES[levelOf(score / 100)]);
}

$("worst").onclick = () => {
  if (!View3D.state.walk || !routeLevels) return;
  const top = routeLevels.indexOf(Math.max(...routeLevels));
  View3D.seek(top / routeLevels.length);
  $("pause").textContent = "Play";
};

let passed = null;

async function onFrame3d(state) {
  const walk = state.walk;
  $("scrub").value = Math.round(state.progress * 1000);
  drawProfile(state.progress);
  if (!walk || !routePhotos.length) return;
  const s = state.progress * walk.total;
  let best = null;
  for (const item of routePhotos) {
    const gap = Math.abs(item.s - s);
    if (gap < 60 && (!best || gap < best.gap)) best = { gap, item };
  }
  if (!best) { $("passing").hidden = true; passed = null; return; }
  if (passed === best.item.id) return;
  const photoId = best.item.id;
  const session = snowWalk;
  passed = photoId;
  const [data, im] = await Promise.all([load(photoId), picture(photoId)]);
  if (passed !== photoId || snowWalk !== session) return;
  const inset = $("inset");
  $("passing").hidden = false;
  inset.width = im.naturalWidth;
  inset.height = im.naturalHeight;
  const ctx = inset.getContext("2d");
  ctx.drawImage(im, 0, 0);
  drawHazards(ctx, data.surface, data.camera.w);
  $("insetText").textContent = describe(data.surface);
  const pose = data.best || data.compass;
  if (session && pose && $("trails").checked) {
    const project = projector(data.camera, pose, inset.width);
    const width = 3 * inset.width / 960;
    for (const [kind, path] of data.trails) {
      const points = [];
      for (let i = 0; i < path.length; i += 2) points.push(project(rad(path[i] / 1000), rad(path[i + 1] / 1000)));
      stroke(ctx, points, COLOURS[kind], width);
    }
    snowFlags(session, photoId).then(flags => {
      if (passed === photoId && snowWalk === session) drawSnow(ctx, data.trails, flags, project, width);
    });
  }
}

function startRoute(levels) {
  const walk = View3D.state.walk;
  routeLevels = levels;
  updateTerrainSnow();
  passed = null;
  const origin = View3D.state.data;
  routePhotos = [];
  for (const p of PHOTOS) {
    const x = (p.lon - origin.lon) * 111320 * Math.cos(rad(origin.lat)), y = (p.lat - origin.lat) * 111320;
    let near = null;
    walk.points.forEach(([wx, wy], i) => {
      const d = Math.hypot(wx - x, wy - y);
      if (d < 30 && (!near || d < near.d)) near = { d, i };
    });
    if (near) routePhotos.push({ id: p.id, s: walk.length[near.i], x, y, ground: p.ground || [] });
  }
  routePhotos.sort((a, b) => a.s - b.s);
  View3D.setHazards(routePhotos);
  $("pause").textContent = "Pause";
}

$("walk3d").onclick = () => {
  if (!showing) return;
  const heading = showing.data.best ? showing.data.best[0] : showing.data.compass ? showing.data.compass[0] : 0;
  const levels = View3D.walkTrail(showing.lat, showing.lon, heading);
  if (!levels) { $("hint").textContent = "No trail close to this photo."; return; }
  startSnowWalk(showing.meta.id);
  startRoute(levels);
};

$("walkMine").onclick = () => {
  if (!showing) return;
  const members = PHOTOS.filter(p => p.seq === showing.meta.seq);
  const origin = View3D.state.data;
  const points = members.map(p => [(p.lon - origin.lon) * 111320 * Math.cos(rad(origin.lat)), (p.lat - origin.lat) * 111320]).filter(([x, y]) => Math.abs(x) < origin.half && Math.abs(y) < origin.half);
  if (!View3D.startWalk(points)) { $("hint").textContent = "This photo is not part of a longer hike."; return; }
  startSnowWalk(showing.meta.id);
  startRoute(members.map(p => p.level === null || p.level === undefined ? -1 : p.level * 100));
};

$("pause").onclick = () => {
  const state = View3D.state;
  if (!state.walk) return;
  if (state.progress >= 1) state.progress = 0;
  state.playing = !state.playing;
  $("pause").textContent = state.playing ? "Pause" : "Play";
};

$("scrub").oninput = () => { View3D.seek($("scrub").value / 1000); $("pause").textContent = "Play"; };

let terrainSnowRequest = 0;

async function updateTerrainSnow() {
  const request = ++terrainSnowRequest;
  const button = $("snow3d");
  View3D.setSnow(null);

  if (
    button.getAttribute("aria-pressed") !== "true" ||
    !View3D.state.data ||
    !showing
  ) return;

  const region = View3D.state.region;
  if (typeof region !== "number") {
    $("hint").textContent = "3D snow is only available for the built-in Swiss terrain.";
    return;
  }
  const anchor = snowWalk?.anchor ?? showing.meta.id;
  const isCurrent = () =>
    request === terrainSnowRequest &&
    region === View3D.state.region &&
    $("terrain").classList.contains("on");

  try {
    const response = await fetch("api/snow", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        start_photo_id: anchor,
        terrain_region: region,
      }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Snow lookup failed.");
    if (isCurrent()) View3D.setSnow(result.snow);
  } catch (error) {
    if (isCurrent()) $("hint").textContent = error.message;
  }
}

$("snow3d").onclick = () => {
  const button = $("snow3d");
  const enabled = button.getAttribute("aria-pressed") !== "true";
  button.setAttribute("aria-pressed", String(enabled));
  button.classList.toggle("on", enabled);
  updateTerrainSnow();
};

$("recolour").onclick = () => {
  const next = View3D.state.mode === "difficulty" ? "official" : "difficulty";
  View3D.setMode(next);
  $("recolour").textContent = next === "difficulty" ? "Difficulty colours" : "Official colours";
};

$("to3d").onclick = () => { openTab("terrain"); setTimeout(() => $("walk3d").click(), 1200); };

let pending = null;

function base64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

async function send(place) {
  if (!pending) return;
  $("status").textContent = "Loading the trail map and elevation, then matching the skyline.";
  let reply;
  try {
    const response = await fetch("api/register", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image: pending, ...place }) });
    reply = await response.json();
  } catch (e) {
    $("status").textContent = "Uploading needs the TrailGuard server: run trail-hazard-map serve.";
    return;
  }
  if (reply.need === "location") { $("where").hidden = false; $("status").textContent = ""; return; }
  if (reply.error) { $("status").textContent = reply.error; return; }
  $("where").hidden = true;
  $("status").textContent = "";
  const meta = { ...reply.meta, regional: !!reply.terrain };
  const id = meta.id;
  if (reply.terrain) View3D.receive(id, reply.terrain);
  uploads.set(id, reply.image);
  cache.set(id, reply.data);
  byId.set(id, PHOTOS.length);
  PHOTOS.push(meta);
  current = PHOTOS.length - 1;
  openTab("view");
}

$("file").onchange = async () => {
  const file = $("file").files[0];
  if (!file) return;
  $("preview").src = URL.createObjectURL(file);
  $("preview").hidden = false;
  $("where").hidden = true;
  pending = await base64(file);
  send({});
};

$("retry").onclick = () => {
  const lat = parseFloat($("lat").value), lon = parseFloat($("lon").value);
  if (Number.isFinite(lat) && Number.isFinite(lon)) send({ lat, lon });
};

document.querySelectorAll("#colouring button").forEach(b => b.onclick = () => {
  colourMode = b.dataset.colour;
  document.querySelectorAll("#colouring button").forEach(o => o.classList.toggle("on", o === b));
  show(current);
});

const STORE = "trailguard-labels";
const queue = PHOTOS.map((p, i) => i).filter(i => PHOTOS[i].label !== null).sort((a, b) => PHOTOS[a].label - PHOTOS[b].label);
let labelIndex = 0;
let labelData = null;
let labelImage = null;

function stored() {
  try { return JSON.parse(localStorage.getItem(STORE)) || {}; } catch (e) { return {}; }
}

function keep(all) {
  localStorage.setItem(STORE, JSON.stringify(all));
}

function drawStrip() {
  const strip = $("strip");
  const width = strip.width = Math.round(strip.clientWidth * devicePixelRatio);
  const height = strip.height = Math.round(130 * devicePixelRatio);
  const ctx = strip.getContext("2d");
  const meta = labelData;
  const centre = meta.compass ? meta.compass[0] : 0;
  const span = 150;
  const heights = meta.horizon.map(v => v / 1000);
  const top = Math.max(...heights) + 4, bottom = Math.min(...heights) - 2;
  const px = az => width * (0.5 + (((az - centre + 540) % 360) - 180) / span);
  const py = el => height * (1 - (el - bottom) / (top - bottom));
  ctx.fillStyle = "#7fb2e5";
  ctx.fillRect(0, 0, width, height);
  ctx.beginPath();
  ctx.moveTo(0, height);
  for (let x = -span / 2; x <= span / 2; x += 0.5) {
    const az = (centre + x + 360) % 360;
    const i = Math.round(az / 360 * heights.length) % heights.length;
    ctx.lineTo(width * (0.5 + x / span), py(heights[i]));
  }
  ctx.lineTo(width, height);
  ctx.fillStyle = "#33453b";
  ctx.fill();
  ctx.font = 11 * devicePixelRatio + "px system-ui";
  const chosen = $("target").value;
  let last = [];
  meta.peaks.forEach(([name, az, el], n) => {
    const x = px(az / 1000);
    if (x < 0 || x > width) return;
    const y = py(el / 1000);
    const picked = String(n) === chosen;
    ctx.fillStyle = picked ? "#ffd60a" : "#fff";
    ctx.beginPath(); ctx.arc(x, y, (picked ? 5 : 2.5) * devicePixelRatio, 0, 7); ctx.fill();
    if (picked || !last.some(l => Math.abs(l - x) < 70 * devicePixelRatio)) {
      ctx.fillText(name, x + 4, Math.max(y - 6, 12 * devicePixelRatio));
      last.push(x);
    }
  });
}

function drawLabels() {
  const canvas = $("labelCanvas");
  canvas.width = labelImage.naturalWidth;
  canvas.height = labelImage.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(labelImage, 0, 0);
  const entry = stored()[PHOTOS[queue[labelIndex]].id] || [];
  const k = canvas.width / labelData.camera.w;
  ctx.font = "600 16px system-ui";
  for (const mark of entry) {
    ctx.fillStyle = mark.type === "peak" ? "#ffd60a" : "#39ff88";
    ctx.beginPath(); ctx.arc(mark.x * k, mark.y * k, 5, 0, 7); ctx.fill();
    if (mark.type === "peak") ctx.fillText(mark.name, mark.x * k + 8, mark.y * k - 8);
  }
  const done = Object.values(stored()).filter(v => v.length).length;
  $("progress").textContent = "Photo " + (labelIndex + 1) + " of " + queue.length + ", " + done + " labelled";
}

async function showLabel(index) {
  if (!queue.length) { $("progress").textContent = "Nothing to label."; return; }
  labelIndex = (index + queue.length) % queue.length;
  const meta = PHOTOS[queue[labelIndex]];
  [labelData, labelImage] = await Promise.all([load(meta.id), picture(meta.id)]);
  const select = $("target");
  select.innerHTML = "";
  select.add(new Option("Skyline", "skyline"));
  labelData.peaks.forEach(([name, , , dist, h], n) => select.add(new Option(name + " (" + h + " m, " + (dist / 1000).toFixed(1) + " km)", String(n))));
  drawStrip();
  drawLabels();
}

function tapLabel(event) {
  const canvas = $("labelCanvas");
  const box = canvas.getBoundingClientRect();
  const k = labelData.camera.w / box.width;
  const x = (event.clientX - box.left) * k, y = (event.clientY - box.top) * k;
  const choice = $("target").value;
  const id = PHOTOS[queue[labelIndex]].id;
  const all = stored();
  let entry = all[id] || [];
  if (choice === "skyline") {
    entry.push({ type: "skyline", x, y });
  } else {
    const [name, az, el] = labelData.peaks[Number(choice)];
    entry = entry.filter(m => !(m.type === "peak" && m.name === name));
    entry.push({ type: "peak", name, azimuth: az / 1000, elevation: el / 1000, x, y });
  }
  all[id] = entry;
  keep(all);
  drawLabels();
}

function exportLabels() {
  const blob = new Blob([JSON.stringify(stored())], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "trailguard-labels.json";
  a.click();
  URL.revokeObjectURL(a.href);
}

document.querySelectorAll("nav button").forEach(b => b.onclick = () => openTab(b.dataset.tab));
document.querySelectorAll("#modes button").forEach(b => b.onclick = () => {
  poseMode = b.dataset.pose;
  document.querySelectorAll("#modes button").forEach(o => o.classList.toggle("on", o === b));
  show(current);
});
["hazards", "trails","snow", "peaks", "ridge", "found"].forEach(id => $(id).onchange = () => show(current));
$("prev").onclick = () => { stopWalk(); show(neighbour(-1)); };
$("next").onclick = () => { stopWalk(); show(neighbour(1)); };
$("play").onclick = () => {
  if (timer) {
    stopWalk();
    show(current);
    return;
  }
  startSnowWalk(PHOTOS[current].id);
  show(current);
  $("play").textContent = "Stop";
  timer = setInterval(() => show(neighbour(1)), 900);
};
$("labelPrev").onclick = () => showLabel(labelIndex - 1);
$("labelNext").onclick = () => showLabel(labelIndex + 1);
$("labelCanvas").onclick = tapLabel;
$("target").onchange = drawStrip;
$("undo").onclick = () => {
  const all = stored();
  const id = PHOTOS[queue[labelIndex]].id;
  (all[id] || []).pop();
  keep(all);
  drawLabels();
};
$("export").onclick = exportLabels;

startMap();
const wanted = location.hash.slice(1).split(":");
if (wanted[0]) {
  if (byId.has(wanted[1])) current = byId.get(wanted[1]);
  openTab(wanted[0]);
}
if ("serviceWorker" in navigator && location.protocol.startsWith("http")) {
  navigator.serviceWorker.register("sw.js");
}
