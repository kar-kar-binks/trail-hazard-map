"use strict";
window.View3D = (() => {
  const LAT_M = 111320;
  const OFFICIAL = [[1, 0.84, 0.04], [1, 0.23, 0.19], [0.23, 0.51, 0.96]];
  const LEVELS = [[0.18, 0.8, 0.44], [1, 0.84, 0.04], [1, 0.5, 0.05], [0.86, 0.08, 0.2]];
  const regions = new Map();
  const waiting = new Map();
  const state = { canvas: null, gl: null, region: -1, data: null, target: [0, 0, 2500], dist: 5200, yaw: 0, pitch: 0.55, mode: "difficulty", walk: null, progress: 0, playing: false, photo: null, dirty: true };
  let terrainProgram, lineProgram, terrain, ribbons, narrow, billboard, markers, boxes, texture, heights, labels;
  let snowFlags = null;

  function receive(n, data) {
    regions.set(n, data);
    (waiting.get(n) || []).forEach(f => f(data));
    waiting.delete(n);
  }

  function fetchRegion(n) {
    if (regions.has(n)) return Promise.resolve(regions.get(n));
    return new Promise((resolve, reject) => {
      if (!waiting.has(n)) {
        waiting.set(n, []);
        const s = document.createElement("script");
        s.src = "terrain/" + n + ".js";
        s.onerror = () => reject(new Error("missing terrain"));
        document.body.appendChild(s);
      }
      waiting.get(n).push(resolve);
    });
  }

  function nearest(lat, lon) {
    let best = 0, bestD = Infinity;
    (window.REGIONS || []).forEach(([a, o], n) => {
      const d = Math.hypot((lat - a) * LAT_M, (lon - o) * LAT_M * Math.cos(a * Math.PI / 180));
      if (d < bestD) { bestD = d; best = n; }
    });
    return best;
  }

  function local(lat, lon) {
    const d = state.data;
    return [(lon - d.lon) * LAT_M * Math.cos(d.lat * Math.PI / 180), (lat - d.lat) * LAT_M];
  }

  function height(x, y) {
    const { size, half } = state.data;
    const fx = Math.min(Math.max((x + half) / (2 * half) * (size - 1), 0), size - 1.001);
    const fy = Math.min(Math.max((half - y) / (2 * half) * (size - 1), 0), size - 1.001);
    const i = Math.floor(fx), j = Math.floor(fy), a = fx - i, b = fy - j;
    const h = (p, q) => heights[q * size + p];
    return (h(i, j) * (1 - a) + h(i + 1, j) * a) * (1 - b) + (h(i, j + 1) * (1 - a) + h(i + 1, j + 1) * a) * b;
  }

  function shader(gl, type, source) {
    const s = gl.createShader(type);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }

  function program(gl, vs, fs) {
    const p = gl.createProgram();
    gl.attachShader(p, shader(gl, gl.VERTEX_SHADER, vs));
    gl.attachShader(p, shader(gl, gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  function buffer(gl, data, target = gl.ARRAY_BUFFER) {
    const b = gl.createBuffer();
    gl.bindBuffer(target, b);
    gl.bufferData(target, data, gl.STATIC_DRAW);
    return b;
  }

  function attribute(gl, p, name, b, size) {
    const at = gl.getAttribLocation(p, name);
    if (at < 0) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.enableVertexAttribArray(at);
    gl.vertexAttribPointer(at, size, gl.FLOAT, false, 0, 0);
  }

  function setup(canvas, labelLayer) {
    state.canvas = canvas;
    labels = labelLayer;
    const gl = canvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true });
    if (!gl) return false;
    state.gl = gl;
    terrainProgram = program(gl, `#version 300 es
      in vec3 position; in vec3 normal; in vec2 uv; uniform mat4 matrix; uniform vec3 eye;
      out vec3 n; out vec2 t; out float z; out float away;
      void main() { n = normal; t = uv; z = position.z; away = distance(position, eye); gl_Position = matrix * vec4(position, 1.0); }`, `#version 300 es
      precision highp float; in vec3 n; in vec2 t; in float z; in float away; uniform sampler2D map; uniform float textured; out vec4 colour;
      void main() {
        float light = 0.45 + 0.65 * max(dot(normalize(n), normalize(vec3(-0.5, 0.35, 0.75))), 0.0);
        vec3 rock = mix(vec3(0.27, 0.36, 0.22), vec3(0.47, 0.43, 0.38), smoothstep(2200.0, 2900.0, z));
        rock = mix(rock, vec3(0.93, 0.95, 0.98), smoothstep(3100.0, 3600.0, z));
        vec3 base = textured > 0.5 ? texture(map, t).rgb * (0.55 + 0.5 * light) : rock * light;
        colour = vec4(mix(base, vec3(0.62, 0.74, 0.86), smoothstep(5000.0, 22000.0, away)), 1.0);
      }`);
    lineProgram = program(gl, `#version 300 es
      in vec3 position; in vec3 tint; in vec2 uv; uniform mat4 matrix; uniform float size; out vec3 c; out vec2 t;
      void main() { c = tint; t = uv; gl_PointSize = size; gl_Position = matrix * vec4(position, 1.0); }`, `#version 300 es
      precision highp float; in vec3 c; in vec2 t; uniform sampler2D map; uniform float kind; out vec4 colour;
      void main() {
        if (kind > 1.5) { colour = texture(map, t); return; }
        if (kind > 0.5) { vec2 q = gl_PointCoord - 0.5; float r = length(q); if (r > 0.5) discard; colour = vec4(r > 0.34 ? vec3(0.0) : c, 1.0); return; }
        colour = vec4(c, 1.0);
      }`);
    gl.enable(gl.DEPTH_TEST);
    controls(canvas);
    requestAnimationFrame(frame);
    return true;
  }

  function mercator(lat, lon, zoom) {
    const n = 2 ** zoom;
    const s = Math.log(Math.tan(Math.PI / 4 + lat * Math.PI / 360));
    return [(lon + 180) / 360 * n, (1 - s / Math.PI) / 2 * n];
  }

  function buildTerrain(withAerialImage) {
    const gl = state.gl;
    const d = state.data, size = d.size, half = d.half;
    const raw = Uint8Array.from(atob(d.heights), c => c.charCodeAt(0));
    heights = Float32Array.from(new Uint16Array(raw.buffer), v => v / 10 + (d.base || 0));
    const position = new Float32Array(size * size * 3), normal = new Float32Array(size * size * 3), uv = new Float32Array(size * size * 2);
    const step = 2 * half / (size - 1);
    const dLat = half / LAT_M, dLon = half / (LAT_M * Math.cos(d.lat * Math.PI / 180));
    const zoom = 15;
    const [x0, y0] = mercator(d.lat + dLat, d.lon - dLon, zoom);
    const [x1, y1] = mercator(d.lat - dLat, d.lon + dLon, zoom);
    const tx0 = Math.floor(x0), ty0 = Math.floor(y0), tx1 = Math.floor(x1), ty1 = Math.floor(y1);
    const wide = tx1 - tx0 + 1, tall = ty1 - ty0 + 1;
    for (let j = 0; j < size; j++) {
      const y = half - j * step;
      const lat = d.lat + y / LAT_M;
      for (let i = 0; i < size; i++) {
        const x = -half + i * step, k = j * size + i;
        const lon = d.lon + x / (LAT_M * Math.cos(d.lat * Math.PI / 180));
        position.set([x, y, heights[k]], 3 * k);
        const l = heights[j * size + Math.max(i - 1, 0)], r = heights[j * size + Math.min(i + 1, size - 1)];
        const up = heights[Math.max(j - 1, 0) * size + i], down = heights[Math.min(j + 1, size - 1) * size + i];
        normal.set([(l - r) / (2 * step), (down - up) / (2 * step), 1], 3 * k);
        const [mx, my] = mercator(lat, lon, zoom);
        uv.set([(mx - tx0) / wide, (my - ty0) / tall], 2 * k);
      }
    }
    const index = new Uint32Array((size - 1) * (size - 1) * 6);
    let n = 0;
    for (let j = 0; j < size - 1; j++) {
      for (let i = 0; i < size - 1; i++) {
        const a = j * size + i;
        index.set([a, a + size, a + 1, a + 1, a + size, a + size + 1], n);
        n += 6;
      }
    }
    terrain = { position: buffer(gl, position), normal: buffer(gl, normal), uv: buffer(gl, uv), index: buffer(gl, index, gl.ELEMENT_ARRAY_BUFFER), count: index.length, textured: 0 };
    if (withAerialImage) drape(tx0, ty0, wide, tall, zoom);
  }

  function drape(tx0, ty0, wide, tall, zoom) {
    const gl = state.gl;
    const region = state.region;
    const sheet = document.createElement("canvas");
    const limit = Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE), 4096);
    const tile = Math.min(256, Math.floor(limit / Math.max(wide, tall)));
    sheet.width = wide * tile;
    sheet.height = tall * tile;
    const ctx = sheet.getContext("2d");
    let left = wide * tall, loaded = 0;
    const done = () => {
      if (--left || region !== state.region || loaded < wide * tall * 0.8) return;
      texture = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, sheet);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      terrain.textured = 1;
      state.dirty = true;
    };
    for (let i = 0; i < wide; i++) {
      for (let j = 0; j < tall; j++) {
        const image = new Image();
        image.crossOrigin = "anonymous";
        image.onload = () => { ctx.drawImage(image, i * tile, j * tile, tile, tile); loaded++; done(); };
        image.onerror = done;
        image.src = `https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/default/current/3857/${zoom}/${tx0 + i}/${ty0 + j}.jpeg`;
      }
    }
  }

  function levelOf(score) {
    return score < 25 ? 0 : score < 50 ? 1 : score < 75 ? 2 : 3;
  }

  function buildTrails() {
  for (const mesh of [ribbons, narrow]) {
    if (!mesh) continue;
    state.gl.deleteBuffer(mesh.position);
    state.gl.deleteBuffer(mesh.tint);
  }
  ribbons = ribbon(7, 7);
  narrow = ribbon(1.6, 2.5);
}

function ribbon(reach, lift) {
const gl = state.gl;
const position = [], tint = [];

  for (const [lineIndex, line] of state.data.trails.entries()) {
    const flags = snowFlags?.[lineIndex];
    const p = line.p, count = p.length / 3;

    for (let i = 0; i + 1 < count; i++) {
      const ax = p[3 * i], ay = p[3 * i + 1];
      const bx = p[3 * i + 3], by = p[3 * i + 4];
      const az = height(ax, ay) + lift, bz = height(bx, by) + lift;
      const length = Math.hypot(bx - ax, by - ay) || 1;
      const sx = -(by - ay) / length * reach;
      const sy = (bx - ax) / length * reach;

      const base = state.mode === "official"
        ? OFFICIAL[line.k]
        : LEVELS[levelOf(Math.max(line.t[i], line.s[i]))];
      const colour = flags?.[i] === 1 || flags?.[i + 1] === 1
        ? [0.5, 0.87, 1]
        : base;

      for (const v of [
        [ax + sx, ay + sy, az],
        [ax - sx, ay - sy, az],
        [bx + sx, by + sy, bz],
        [bx + sx, by + sy, bz],
        [ax - sx, ay - sy, az],
        [bx - sx, by - sy, bz],
      ]) {
        position.push(...v);
        tint.push(...colour);
      }
    }
  }

  return {
    position: buffer(gl, new Float32Array(position)),
    tint: buffer(gl, new Float32Array(tint)),
    count: position.length / 3,
  };
}

  function setPhotos(list) {
    const gl = state.gl;
    const position = [], tint = [];
    for (const p of list) {
      const [x, y] = local(p.lat, p.lon);
      if (Math.abs(x) > state.data.half || Math.abs(y) > state.data.half) continue;
      position.push(x, y, height(x, y) + 14);
      tint.push(...(p.source === "skyline" ? [0.18, 0.9, 0.45] : p.source === "walk" ? [0.35, 0.78, 0.98] : [0.65, 0.68, 0.67]));
    }
    markers = { position: buffer(gl, new Float32Array(position)), tint: buffer(gl, new Float32Array(tint)), count: position.length / 3 };
  }

  function buildBillboard(photo) {
    const gl = state.gl;
    billboard = null;
    if (!photo || !photo.data.best || !photo.image) return;
    const [x, y] = local(photo.lat, photo.lon);
    const eye = [x, y, height(x, y) + 2];
    const R = window.rotationOf(photo.data.best.slice(0, 3));
    const cam = photo.data.camera;
    const f = cam.f * (photo.data.best[3] || 1);
    const depth = 220;
    const corner = (u, v) => {
      const a = (u - cam.cx) / f, b = (v - cam.cy) / f;
      return [0, 1, 2].map(i => eye[i] + depth * (R[2][i] + a * R[0][i] + b * R[1][i]));
    };
    const quad = [corner(0, 0), corner(cam.w, 0), corner(0, cam.h), corner(cam.w, cam.h)];
    const position = new Float32Array([quad[0], quad[2], quad[1], quad[1], quad[2], quad[3]].flat());
    const uv = new Float32Array([0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1]);
    const rays = [];
    for (const q of quad) rays.push(...eye, ...q);
    for (const [i, j] of [[0, 1], [1, 3], [3, 2], [2, 0]]) rays.push(...quad[i], ...quad[j]);
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, photo.image);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const white = new Float32Array(rays.length).fill(1);
    billboard = { position: buffer(gl, position), uv: buffer(gl, uv), texture: t, rays: buffer(gl, new Float32Array(rays)), white: buffer(gl, white), lines: rays.length / 3, eye, heading: photo.data.best[0] };
  }

  async function show(lat, lon, photos, photo) {
    const n = photo.meta.regional ? photo.meta.id : nearest(lat, lon);
    if (n !== state.region) {
      const data = await fetchRegion(n);
      state.region = n;
      state.data = data;
      snowFlags = null;
      texture = null;
      buildTerrain(!photo.meta.regional);
      buildTrails();
    }
    setPhotos(photos);
    state.photo = photo;
    buildBillboard(photo);
    const [x, y] = local(lat, lon);
    state.target = [x, y, height(x, y)];
    state.walk = null;
    state.playing = false;
    setHazards(photos.map(p => { const [px, py] = local(p.lat, p.lon); return { x: px, y: py, ground: Math.hypot(px - x, py - y) < 400 ? p.ground || [] : [] }; }));
    state.dist = 1400;
    state.pitch = 0.38;
    state.yaw = billboard ? billboard.heading * Math.PI / 180 : 0;
    state.dirty = true;
  }

  function setSnow(flags) {
  if (snowFlags === flags) return;
  snowFlags = flags;
  if (state.data) buildTrails();
  state.dirty = true;
  }

  function setMode(mode) {
    state.mode = mode;
    if (state.data) buildTrails();
    state.dirty = true;
  }

  function path(points) {
    const out = [], length = [0];
    for (const [x, y] of points) {
      const last = out[out.length - 1];
      if (!last) { out.push([x, y]); continue; }
      const d = Math.hypot(x - last[0], y - last[1]);
      if (d < 3 || d > 150) continue;
      out.push([x, y]);
      length.push(length[length.length - 1] + d);
    }
    return { points: out, length, total: length[length.length - 1] };
  }

  function along(walk, s) {
    const d = Math.min(Math.max(s, 0), walk.total);
    let i = 1;
    while (i < walk.length.length - 1 && walk.length[i] < d) i++;
    const f = (d - walk.length[i - 1]) / Math.max(walk.length[i] - walk.length[i - 1], 1e-6);
    const a = walk.points[i - 1], b = walk.points[i];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
  }

  function trailFrom(lat, lon, heading) {
    const [x, y] = local(lat, lon);
    const pieces = state.data.trails.map(line => {
      const out = [];
      for (let i = 0; i < line.p.length; i += 3) out.push([line.p[i], line.p[i + 1], Math.max(line.t[i / 3], line.s[i / 3])]);
      return out;
    });
    let best = null;
    pieces.forEach((piece, n) => piece.forEach(([px, py], i) => {
      const d = Math.hypot(px - x, py - y);
      if (!best || d < best.d) best = { d, n, i };
    }));
    if (!best) return [];
    const used = new Set([best.n]);
    const piece = pieces[best.n];
    const ahead = [Math.sin(heading * Math.PI / 180), Math.cos(heading * Math.PI / 180)];
    const forward = piece.slice(best.i), backward = piece.slice(0, best.i + 1).reverse();
    const faces = part => part.length > 1 ? (part[Math.min(4, part.length - 1)][0] - part[0][0]) * ahead[0] + (part[Math.min(4, part.length - 1)][1] - part[0][1]) * ahead[1] : -Infinity;
    const route = (faces(forward) >= faces(backward) ? forward : backward).slice();
    let length = route.length * 25;
    while (length < 2500 && route.length > 1) {
      const end = route[route.length - 1], before = route[Math.max(route.length - 4, 0)];
      const dir = Math.atan2(end[0] - before[0], end[1] - before[1]);
      let next = null;
      pieces.forEach((other, n) => {
        if (used.has(n) || other.length < 2) return;
        for (const part of [other, other.slice().reverse()]) {
          if (Math.hypot(part[0][0] - end[0], part[0][1] - end[1]) > 30) continue;
          const q = part[Math.min(4, part.length - 1)];
          let turn = Math.abs(Math.atan2(q[0] - part[0][0], q[1] - part[0][1]) - dir);
          if (turn > Math.PI) turn = 2 * Math.PI - turn;
          if (!next || turn < next.turn) next = { turn, n, part };
        }
      });
      if (!next || next.turn > 2.4) break;
      used.add(next.n);
      route.push(...next.part.slice(1));
      length += (next.part.length - 1) * 25;
    }
    return route;
  }

  function startWalk(points) {
    const walk = path(points);
    if (walk.points.length < 2) return false;
    state.walk = walk;
    state.progress = 0;
    state.playing = true;
    state.last = null;
    state.dirty = true;
    return true;
  }

  function walkTrail(lat, lon, heading) {
    const route = trailFrom(lat, lon, heading);
    if (!startWalk(route.map(p => [p[0], p[1]]))) return null;
    return route.map(p => p[2]);
  }

  const HAZARD = [[1, 0.27, 0.23], [0.49, 0.48, 1], [1, 1, 1], [0.2, 0.84, 0.29]];

  function setHazards(list) {
    const gl = state.gl;
    const position = [], tint = [];
    for (const photo of list) {
      for (const [kind, east, north, size] of photo.ground) {
        const x = photo.x + east, y = photo.y + north;
        const r = Math.max(size / 2, 0.8), z = height(x, y) + 2.6, top = z + 2 * r;
        const c = [[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]];
        for (let i = 0; i < 4; i++) {
          const a = c[i], b = c[(i + 1) % 4];
          position.push(a[0], a[1], z, b[0], b[1], z, a[0], a[1], top, b[0], b[1], top, a[0], a[1], z, a[0], a[1], top);
          for (let k = 0; k < 6; k++) tint.push(...HAZARD[kind]);
        }
      }
    }
    boxes = { position: buffer(gl, new Float32Array(position)), tint: buffer(gl, new Float32Array(tint)), count: position.length / 3 };
    state.dirty = true;
  }

  function camera() {
    if (state.walk) {
      const s = state.progress * state.walk.total;
      const here = along(state.walk, s), behind = along(state.walk, s - 25), front = along(state.walk, s + 90);
      let dx = front[0] - behind[0], dy = front[1] - behind[1];
      const d = Math.hypot(dx, dy) || 1;
      dx /= d;
      dy /= d;
      const eye = [here[0] - dx * 30, here[1] - dy * 30, 0];
      eye[2] = Math.max(height(eye[0], eye[1]), height(here[0], here[1])) + 20;
      return { eye, at: [here[0] + dx * 40, here[1] + dy * 40, height(here[0] + dx * 40, here[1] + dy * 40) + 6], here };
    }
    const c = Math.cos(state.pitch), t = state.target;
    const eye = [t[0] - state.dist * c * Math.sin(state.yaw), t[1] - state.dist * c * Math.cos(state.yaw), t[2] + state.dist * Math.sin(state.pitch)];
    eye[2] = Math.max(eye[2], height(eye[0], eye[1]) + 30);
    return { eye, at: t };
  }

  function lookAt(eye, at, aspect) {
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const norm = a => { const l = Math.hypot(...a) || 1; return a.map(v => v / l); };
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const f = norm(sub(at, eye)), r = norm(cross(f, [0, 0, 1])), u = cross(r, f);
    const g = 1 / Math.tan(0.45), near = 4, far = 60000;
    const p = [g / Math.max(aspect, 1), g * Math.min(aspect, 1)];
    if (aspect >= 1) { p[0] = g / aspect * 1.2; p[1] = g * 1.2; }
    const a = (far + near) / (near - far), b = 2 * far * near / (near - far);
    const z = [-f[0], -f[1], -f[2]];
    const tr = [-dot(r, eye), -dot(u, eye), -dot(z, eye)];
    return new Float32Array([
      p[0] * r[0], p[1] * u[0], a * z[0], -z[0],
      p[0] * r[1], p[1] * u[1], a * z[1], -z[1],
      p[0] * r[2], p[1] * u[2], a * z[2], -z[2],
      p[0] * tr[0], p[1] * tr[1], a * tr[2] + b, -tr[2]]);
  }

  function draw() {
    const gl = state.gl, canvas = state.canvas;
    const w = Math.round(canvas.clientWidth * devicePixelRatio), h = Math.round(canvas.clientHeight * devicePixelRatio);
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.62, 0.74, 0.86, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const view = camera();
    const matrix = lookAt(view.eye, view.at, w / h);
    const reset = () => { for (let i = 0; i < 8; i++) gl.disableVertexAttribArray(i); };
    reset();
    gl.useProgram(terrainProgram);
    gl.uniformMatrix4fv(gl.getUniformLocation(terrainProgram, "matrix"), false, matrix);
    gl.uniform3fv(gl.getUniformLocation(terrainProgram, "eye"), view.eye);
    gl.uniform1f(gl.getUniformLocation(terrainProgram, "textured"), terrain.textured);
    if (texture) gl.bindTexture(gl.TEXTURE_2D, texture);
    attribute(gl, terrainProgram, "position", terrain.position, 3);
    attribute(gl, terrainProgram, "normal", terrain.normal, 3);
    attribute(gl, terrainProgram, "uv", terrain.uv, 2);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, terrain.index);
    gl.drawElements(gl.TRIANGLES, terrain.count, gl.UNSIGNED_INT, 0);
    reset();
    gl.useProgram(lineProgram);
    const kind = gl.getUniformLocation(lineProgram, "kind");
    gl.uniformMatrix4fv(gl.getUniformLocation(lineProgram, "matrix"), false, matrix);
    gl.uniform1f(kind, 0);
    const shown = state.walk ? narrow : ribbons;
    attribute(gl, lineProgram, "position", shown.position, 3);
    attribute(gl, lineProgram, "tint", shown.tint, 3);
    gl.drawArrays(gl.TRIANGLES, 0, shown.count);
    if (boxes && boxes.count) {
      reset();
      gl.uniform1f(kind, 0);
      attribute(gl, lineProgram, "position", boxes.position, 3);
      attribute(gl, lineProgram, "tint", boxes.tint, 3);
      gl.drawArrays(gl.LINES, 0, boxes.count);
    }
    if (markers && !state.walk) {
      reset();
      gl.uniform1f(kind, 1);
      gl.uniform1f(gl.getUniformLocation(lineProgram, "size"), 6 * devicePixelRatio);
      attribute(gl, lineProgram, "position", markers.position, 3);
      attribute(gl, lineProgram, "tint", markers.tint, 3);
      gl.drawArrays(gl.POINTS, 0, markers.count);
    }
    if (billboard && !state.walk) {
      reset();
      gl.uniform1f(kind, 2);
      gl.bindTexture(gl.TEXTURE_2D, billboard.texture);
      attribute(gl, lineProgram, "position", billboard.position, 3);
      attribute(gl, lineProgram, "uv", billboard.uv, 2);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      reset();
      gl.uniform1f(kind, 0);
      attribute(gl, lineProgram, "position", billboard.rays, 3);
      attribute(gl, lineProgram, "tint", billboard.white, 3);
      gl.drawArrays(gl.LINES, 0, billboard.lines);
    }
    drawLabels(matrix, view.eye);
  }

  function hidden(eye, point) {
    for (let i = 2; i < 40; i++) {
      const f = i / 42;
      const x = eye[0] + (point[0] - eye[0]) * f, y = eye[1] + (point[1] - eye[1]) * f;
      if (height(x, y) > eye[2] + (point[2] - eye[2]) * f + 25) return true;
    }
    return false;
  }

  function drawLabels(m, eye) {
    labels.textContent = "";
    const used = [];
    for (const [name, x, y, z] of state.data.peaks) {
      const q = [x, y, z + 60];
      const cw = m[3] * q[0] + m[7] * q[1] + m[11] * q[2] + m[15];
      if (cw <= 0) continue;
      const sx = ((m[0] * q[0] + m[4] * q[1] + m[8] * q[2] + m[12]) / cw + 1) / 2 * state.canvas.clientWidth;
      const sy = (1 - (m[1] * q[0] + m[5] * q[1] + m[9] * q[2] + m[13]) / cw) / 2 * state.canvas.clientHeight;
      if (sx < 40 || sx > state.canvas.clientWidth - 40 || sy < 14 || sy > state.canvas.clientHeight - 10) continue;
      if (used.some(u => Math.abs(u[0] - sx) < 110 && Math.abs(u[1] - sy) < 22) || hidden(eye, q)) continue;
      used.push([sx, sy]);
      const span = document.createElement("span");
      span.textContent = name + " " + z;
      span.style.left = sx + "px";
      span.style.top = sy + "px";
      labels.appendChild(span);
      if (used.length >= 9) break;
    }
  }

  function frame(time) {
    if (state.data && state.canvas.clientWidth) {
      if (state.walk && state.playing) {
        const dt = state.last ? Math.min((time - state.last) / 1000, 0.1) : 0;
        state.progress = Math.min(1, state.progress + dt * 55 / state.walk.total);
        if (state.progress >= 1) state.playing = false;
        state.dirty = true;
      }
      state.last = time;
      if (state.dirty || state.canvas.width !== Math.round(state.canvas.clientWidth * devicePixelRatio)) {
        state.dirty = false;
        draw();
        if (state.onframe) state.onframe(state);
      }
    }
    requestAnimationFrame(frame);
  }

  function pan(dx, dy) {
    const s = state.dist / state.canvas.clientHeight;
    const c = Math.cos(state.yaw), n = Math.sin(state.yaw);
    const x = state.target[0] - dx * s * c + dy * s * n;
    const y = state.target[1] + dx * s * n + dy * s * c;
    const half = state.data.half * 0.95;
    state.target = [Math.min(Math.max(x, -half), half), Math.min(Math.max(y, -half), half), 0];
    state.target[2] = height(state.target[0], state.target[1]);
  }

  function controls(canvas) {
    const held = new Map();
    let spread = 0;
    const leaveWalk = () => {
      if (!state.walk) return;
      const view = camera();
      state.target = [view.here[0], view.here[1], height(view.here[0], view.here[1])];
      state.yaw = Math.atan2(view.at[0] - view.eye[0], view.at[1] - view.eye[1]);
      state.dist = 500;
      state.walk = null;
      state.playing = false;
    };
    const zoom = factor => { state.dist = Math.min(Math.max(state.dist * factor, 120), 25000); state.dirty = true; };
    canvas.addEventListener("pointerdown", e => { canvas.setPointerCapture(e.pointerId); held.set(e.pointerId, [e.clientX, e.clientY]); spread = 0; });
    const release = e => { held.delete(e.pointerId); spread = 0; };
    canvas.addEventListener("pointerup", release);
    canvas.addEventListener("pointercancel", release);
    canvas.addEventListener("pointermove", e => {
      const last = held.get(e.pointerId);
      if (!last || !state.data) return;
      const dx = e.clientX - last[0], dy = e.clientY - last[1];
      held.set(e.pointerId, [e.clientX, e.clientY]);
      leaveWalk();
      if (held.size === 2) {
        const [a, b] = [...held.values()];
        const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        if (spread) zoom(spread / d);
        spread = d;
        pan(dx / 2, dy / 2);
      } else if (e.shiftKey || e.buttons === 2) {
        pan(dx, dy);
      } else {
        state.yaw -= dx * 0.006;
        state.pitch = Math.min(Math.max(state.pitch + dy * 0.005, 0.03), 1.45);
      }
      state.dirty = true;
    });
    canvas.addEventListener("wheel", e => { e.preventDefault(); if (state.data) { leaveWalk(); zoom(Math.exp(e.deltaY * 0.0012)); } }, { passive: false });
    canvas.addEventListener("contextmenu", e => e.preventDefault());
  }

  function seek(progress) {
    if (!state.walk) return;
    state.progress = progress;
    state.playing = false;
    state.dirty = true;
  }

  return {
  setup, show, setMode, setSnow, walkTrail, startWalk,
  seek, setHazards, receive, height, state,
};
})();
