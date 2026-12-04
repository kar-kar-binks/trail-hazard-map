"use strict";
const PHOTOS = window.PHOTOS || [];
const COLOURS = ["#ffd60a", "#ff3b30", "#3b82f6"];
const cache = new Map();
const waiting = new Map();
const byId = new Map(PHOTOS.map((p, i) => [p.id, i]));
const $ = id => document.getElementById(id);
const rad = d => d * Math.PI / 180;
const deg = r => r * 180 / Math.PI;
let current = Math.max(0, PHOTOS.findIndex(p => p.good));
let poseMode = "best";
let timer = null;
let map = null;
let marker = null;

window.TG = { add(id, data) { cache.set(id, data); (waiting.get(id) || []).forEach(f => f(data)); waiting.delete(id); } };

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

function picture(id) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = reject;
    im.src = "photos/" + id + ".jpg";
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

async function show(index) {
  current = (index + PHOTOS.length) % PHOTOS.length;
  const meta = PHOTOS[current];
  const [data, im] = await Promise.all([load(meta.id), picture(meta.id)]);
  if (PHOTOS[current].id !== meta.id) return;
  const canvas = $("canvas");
  canvas.width = im.naturalWidth;
  canvas.height = im.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(im, 0, 0);
  const pose = poseMode === "compass" ? data.compass : (data.best || data.compass);
  const badge = $("badge");
  badge.textContent = meta.source === "skyline" ? "matched to skyline" : meta.source === "walk" ? "carried from walk" : "no reliable match";
  badge.className = meta.source === "none" ? "low" : "good";
  if (!pose) return;
  const project = projector(data.camera, pose, canvas.width);
  const scale = canvas.width / 960;
  if ($("ridge").checked) stroke(ctx, horizonLine(data, project), "#ff4fd8", 2 * scale);
  if ($("trails").checked) {
    for (const [kind, path] of data.trails) {
      const pts = [];
      for (let i = 0; i < path.length; i += 2) pts.push(project(rad(path[i] / 1000), rad(path[i + 1] / 1000)));
      stroke(ctx, pts, COLOURS[kind], 4 * scale);
    }
  }
  if ($("found").checked && data.points) {
    ctx.fillStyle = "#39ff88";
    const k = canvas.width / data.camera.w;
    for (const [x, y] of data.points) ctx.fillRect(x * k - 2, y * k - 2, 4, 4);
  }
  if ($("peaks").checked) drawPeaks(ctx, data, project, canvas.width, canvas.height);
  const turn = data.compass && data.best ? ((data.best[0] - data.compass[0] + 540) % 360) - 180 : null;
  $("info").textContent = "Photo " + meta.id + ". Heading " + ((pose[0] + 360) % 360).toFixed(0) + "°" +
    (turn === null || meta.source === "none" ? "" : ", " + Math.abs(turn).toFixed(1) + "° from the phone compass") + ".";
  if (map) {
    marker.setLatLng([meta.lat, meta.lon]);
  }
}

function openTab(name) {
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("on", t.id === name));
  document.querySelectorAll("nav button").forEach(b => b.classList.toggle("on", b.dataset.tab === name));
  if (name !== "view") stopWalk();
  if (name === "view") show(current);
  if (name === "label") showLabel(labelIndex);
  if (name === "map" && map) map.invalidateSize();
}

function stopWalk() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "Walk";
}

function neighbour(step) {
  const seq = PHOTOS[current].seq;
  let i = current + step;
  if (!PHOTOS[i] || PHOTOS[i].seq !== seq) i = PHOTOS.findIndex(p => p.seq === seq);
  return i;
}

function startMap() {
  if (!window.L || !PHOTOS.length) { $("leaflet").textContent = "Map needs a network connection. Use the Photo tab."; return; }
  map = L.map("leaflet").setView([PHOTOS[current].lat, PHOTOS[current].lon], 12);
  L.tileLayer("https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.pixelkarte-farbe/default/current/3857/{z}/{x}/{y}.jpeg", { maxZoom: 18, attribution: "&copy; swisstopo" }).addTo(map);
  L.tileLayer("https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swisstlm3d-wanderwege/default/current/3857/{z}/{x}/{y}.png", { maxZoom: 18, opacity: 0.7 }).addTo(map);
  const renderer = L.canvas({ padding: 0.3 });
  PHOTOS.forEach((p, i) => {
    L.circleMarker([p.lat, p.lon], { renderer, radius: 7, weight: 1, color: "#000", fillOpacity: 0.9, fillColor: p.source === "skyline" ? "#2ecc71" : p.source === "walk" ? "#5ac8fa" : "#9aa5a0" })
      .on("click", () => { current = i; openTab("view"); }).addTo(map);
  });
  marker = L.circleMarker([PHOTOS[current].lat, PHOTOS[current].lon], { radius: 12, color: "#fff", weight: 3, fill: false }).addTo(map);
}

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
["trails", "peaks", "ridge", "found"].forEach(id => $(id).onchange = () => show(current));
$("prev").onclick = () => { stopWalk(); show(neighbour(-1)); };
$("next").onclick = () => { stopWalk(); show(neighbour(1)); };
$("play").onclick = () => {
  if (timer) return stopWalk();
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
