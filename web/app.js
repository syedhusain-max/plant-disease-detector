import { pilBilinearResize } from "./resize.js";

const IMG_SIZE = 224;              // the model's input size
const CONFIDENT_FROM = 0.85;       // at or above: a plain answer
const UNSURE_BELOW = 0.5;          // below: "not sure"; in between: "possibly ..., not certain"
// On held-out real field photos, answers at 85%+ were right 77% of the time; 50-85% answers were
// right about half the time (the right one was in the top 3 for 82%). Studio photos: 99.4% at 85%+.
//
// "Is this like the leaves it was trained on?" The model's 1,280-number fingerprint of the photo is
// compared with the average fingerprint of each leaf type, kept separately for studio photos
// (PlantVillage) and real field photos (PlantDoc): 66 averages in all. Cut-off chosen on validation
// photos: no studio leaf rejected, 5.7% of field-validation photos rejected, every non-leaf image
// (people, animals, objects, text, noise) rejected.
const LEAF_MATCH_MIN = 0.57;
const MAX_PIXELS = 12_000_000;     // iOS Safari can't draw much larger images on a canvas
const ORT_VERSION = "1.31.1";
// The engine that runs the model in the browser. Two public CDNs, tried in order.
// A "?ort=<folder>/" URL parameter points it at local copies instead (used for testing).
const ORT_SOURCES = [
  new URLSearchParams(location.search).get("ort"),
  `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`,
  `https://unpkg.com/onnxruntime-web@${ORT_VERSION}/dist/`,
].filter(Boolean);

const EXAMPLES = [
  ["tomato-late-blight.jpg", "Tomato, late blight"],
  ["potato-early-blight.jpg", "Potato, early blight"],
  ["corn-maize-common-rust.jpg", "Corn, common rust"],
  ["grape-black-rot.jpg", "Grape, black rot"],
  ["apple-apple-scab.jpg", "Apple, apple scab"],
  ["peach-bacterial-spot.jpg", "Peach, bacterial spot"],
  ["strawberry-leaf-scorch.jpg", "Strawberry, leaf scorch"],
  ["pepper-bell-healthy.jpg", "Bell pepper, healthy"],
];

const $ = (id) => document.getElementById(id);
const els = {
  drop: $("drop"), specimen: $("specimen"), dropEmpty: $("drop-empty"),
  file: $("file"), camera: $("camera"), choose: $("choose"),
  slip: $("slip"), note: $("slip-note"),
  plant: $("f-plant"), condition: $("f-condition"), confidence: $("f-confidence"),
  by: $("f-by"), date: $("f-date"),
  others: $("others"), othersList: $("others-list"),
  examples: $("examples"), classList: $("class-list"),
};

let ort = null;
let session = null;
let labels = [];
let centroids = null; // Float32Array, 38 x 1280, each row already unit-length
let busy = false;
let pending = null; // a photo chosen before the model finished loading

// ---------------------------------------------------------------- labels
function split(label) {
  // "Tomato___Late_blight" -> { plant: "Tomato", condition: "Late blight" }
  const [rawPlant, rawCond = ""] = label.split("___");
  let plant = rawPlant.replace(/_/g, " ").replace(/,/g, "").trim();
  plant = plant.replace(/\s*\(including sour\)/i, "").replace(/\s*\(maize\)/i, " (maize)");
  if (/^Pepper bell$/i.test(plant)) plant = "Bell pepper";
  let condition = rawCond.replace(/_/g, " ").replace(/\s+/g, " ").trim();
  if (condition) condition = condition[0].toUpperCase() + condition.slice(1);
  return { plant, condition: condition || "Unknown" };
}
const isHealthy = (label) => /healthy/i.test(label);
const pct = (p) => (p < 0.0005 ? "<0.1" : p >= 0.9995 ? "99.9" : (p * 100).toFixed(1)) + "%";

// ---------------------------------------------------------------- slip
function setSlip(state, fields, note) {
  els.slip.dataset.state = state;
  for (const k of ["plant", "condition", "confidence", "by", "date"]) {
    els[k].textContent = fields?.[k] ?? "\u00a0";
  }
  els.note.textContent = note ?? "";
  els.slip.classList.remove("is-placed");
  void els.slip.offsetWidth; // restart the placement animation
  if (state !== "loading" && state !== "ready") els.slip.classList.add("is-placed");
}

function showError(message) {
  setSlip("error", null, message);
  els.others.hidden = true;
}

const today = () =>
  new Date().toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" });

// ---------------------------------------------------------------- model
async function loadOrt() {
  let lastError;
  for (const base of ORT_SOURCES) {
    try {
      const mod = await import(`${base}ort.wasm.min.mjs`);
      const o = mod.default ?? mod;
      o.env.wasm.wasmPaths = base;
      o.env.wasm.numThreads = 1; // works everywhere, no special server headers needed
      return o;
    } catch (e) {
      lastError = e;
    }
  }
  throw lastError;
}

async function fetchModel() {
  const res = await fetch("model.onnx");
  if (!res.ok) throw new Error(`model download failed (${res.status})`);
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const buf = new Uint8Array(total);
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > buf.length) { // size header was wrong; fall back to growing
      const bigger = new Uint8Array(Math.max(buf.length * 2, got + value.length));
      bigger.set(buf.subarray(0, got));
      return finishGrowing(reader, bigger, got, value);
    }
    buf.set(value, got);
    got += value.length;
    els.note.textContent = `Loading the model: ${Math.round((got / total) * 100)}% of 9 MB (only the first time)…`;
  }
  return buf.subarray(0, got);
}

async function finishGrowing(reader, buf, got, value) {
  let chunk = value;
  for (;;) {
    if (got + chunk.length > buf.length) {
      const bigger = new Uint8Array((got + chunk.length) * 2);
      bigger.set(buf.subarray(0, got));
      buf = bigger;
    }
    buf.set(chunk, got);
    got += chunk.length;
    const { done, value: next } = await reader.read();
    if (done) return buf.subarray(0, got);
    chunk = next;
  }
}

async function init() {
  buildExamples();
  try {
    const [o, labelList, centroidBytes, modelBytes] = await Promise.all([
      loadOrt(),
      fetch("labels.json").then((r) => r.json()),
      fetch("centroids.bin").then((r) => { if (!r.ok) throw new Error("centroids missing"); return r.arrayBuffer(); }),
      fetchModel(),
    ]);
    ort = o;
    labels = labelList;
    centroids = new Float32Array(centroidBytes);
    buildClassList();
    session = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"] });
    // one warm-up run so the first real photo is fast
    await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", new Float32Array(IMG_SIZE * IMG_SIZE * 3), [1, IMG_SIZE, IMG_SIZE, 3]) });
    setSlip("ready", null, "Ready. Upload a leaf photo, or try one of the examples below.");
    document.documentElement.dataset.ready = "true";
    if (pending) { const p = pending; pending = null; identify(p.source, p.exampleName); }
  } catch (e) {
    console.error(e);
    showError("The model couldn't load. Check your internet connection and reload the page.");
    document.documentElement.dataset.ready = "error";
  }
}

// ---------------------------------------------------------------- image -> pixels
async function decode(source) {
  // createImageBitmap respects the photo's rotation (EXIF), like the original app.
  let bmp = await createImageBitmap(source);
  const px = bmp.width * bmp.height;
  if (px > MAX_PIXELS) {
    // Very large photos (e.g. 24 MP phone pictures) are shrunk first so every browser can read them.
    const s = Math.sqrt(MAX_PIXELS / px);
    const w = Math.max(1, Math.round(bmp.width * s)), h = Math.max(1, Math.round(bmp.height * s));
    bmp.close?.();
    bmp = await createImageBitmap(source, { resizeWidth: w, resizeHeight: h, resizeQuality: "high" });
  }
  const canvas = document.createElement("canvas");
  canvas.width = bmp.width;
  canvas.height = bmp.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  const { data } = ctx.getImageData(0, 0, bmp.width, bmp.height);
  const out = { rgba: data, w: bmp.width, h: bmp.height };
  bmp.close?.();
  return out;
}

function toTensor({ rgba, w, h }) {
  // Same as the original app: Pillow bilinear resize to 224x224, raw 0-255 pixels (the model rescales itself).
  const rgb = pilBilinearResize(rgba, w, h, IMG_SIZE, IMG_SIZE);
  const f = new Float32Array(rgb.length);
  for (let i = 0; i < rgb.length; i++) f[i] = rgb[i];
  return new ort.Tensor("float32", f, [1, IMG_SIZE, IMG_SIZE, 3]);
}

function leafMatch(feat) {
  // cosine similarity between the photo's fingerprint and the closest leaf-type average
  let norm = 0;
  for (let j = 0; j < feat.length; j++) norm += feat[j] * feat[j];
  norm = Math.sqrt(norm) || 1;
  const n = feat.length;
  let best = -1;
  for (let c = 0; c < centroids.length / n; c++) {
    let dot = 0;
    for (let j = 0; j < n; j++) dot += feat[j] * centroids[c * n + j];
    best = Math.max(best, dot / norm);
  }
  return best;
}

// ---------------------------------------------------------------- identify
async function identify(source, exampleName = null) {
  showSpecimen(source);
  markExample(exampleName);
  if (!session) {
    pending = { source, exampleName };
    if (els.slip.dataset.state !== "error") setSlip("loading", null, "Your photo is ready. Waiting for the model to finish loading…");
    return;
  }
  if (busy) return;
  busy = true;
  els.choose.disabled = true;
  setSlip("loading", null, "Looking at the leaf…");
  try {
    const blob = typeof source === "string" ? await (await fetch(source)).blob() : source;
    let pixels;
    try {
      pixels = await decode(blob);
    } catch {
      showError("This file couldn't be opened as a photo. Try a JPG or PNG image.");
      return;
    }
    const t0 = performance.now();
    const output = await session.run({ [session.inputNames[0]]: toTensor(pixels) });
    const ms = performance.now() - t0;
    const probs = output[session.outputNames[0]].data;
    const match = leafMatch(output[session.outputNames[1]].data);
    render(Array.from(probs), ms, match);
  } catch (e) {
    console.error(e);
    showError("Something went wrong while reading this photo. Try another one, or reload the page.");
  } finally {
    busy = false;
    els.choose.disabled = false;
  }
}

function render(probs, ms, match) {
  window.__lastProbs = probs; // used by the automated test
  window.__lastMatch = match;
  if (match < LEAF_MATCH_MIN) {
    setSlip("unknown", {
      plant: "Not recognised",
      condition: "\u2014",
      confidence: "\u2014",
      by: `MobileNetV2, on this device, in ${Math.max(1, Math.round(ms))} ms`,
      date: today(),
    }, "This doesn't look like the leaf photos it was trained on, so it won't guess. Try one leaf from one of the 14 crops it knows, filling most of the frame. The list is further down the page.");
    document.documentElement.dataset.result = "unknown";
    els.others.hidden = true;
    scrollToSlipOnPhone();
    return;
  }
  const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
  const [topP, topI] = order[0];
  const top = split(labels[topI]);
  const fields = {
    plant: top.plant,
    condition: top.condition,
    confidence: pct(topP),
    by: `MobileNetV2, on this device, in ${Math.max(1, Math.round(ms))} ms`,
    date: today(),
  };
  let state, note;
  if (topP < UNSURE_BELOW) {
    state = "unsure";
    fields.condition = `${top.condition}?`;
    note = "Not sure. This is only its best guess. It works best with one leaf filling most of the photo, from one of the 14 crops it knows.";
  } else if (topP < CONFIDENT_FROM) {
    state = "unsure";
    fields.condition = `Possibly ${top.condition.toLowerCase()}`;
    note = "Not certain. Check the other possibilities below too: the right answer is usually among the top three. A plant expert can confirm.";
  } else if (isHealthy(labels[topI])) {
    state = "healthy";
    note = "No disease found on this leaf.";
  } else {
    state = "disease";
    note = "A model's guess, not a diagnosis. Check with a local agronomist before treating crops.";
  }
  setSlip(state, fields, note);
  document.documentElement.dataset.result = labels[topI];

  els.othersList.replaceChildren(
    ...order.slice(1, 5).map(([p, i]) => {
      const { plant, condition } = split(labels[i]);
      const li = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = `${plant}: ${condition.toLowerCase()}`;
      const val = document.createElement("span");
      val.className = "pct";
      val.textContent = pct(p);
      const bar = document.createElement("span");
      bar.className = "bar";
      const fill = document.createElement("span");
      fill.style.width = `${Math.max(0.5, p * 100)}%`;
      bar.append(fill);
      li.append(name, val, bar);
      return li;
    }),
  );
  els.others.hidden = false;
  scrollToSlipOnPhone();
}

function scrollToSlipOnPhone() {
  // on a phone the slip sits below the photo: bring the answer into view
  if (matchMedia("(max-width: 760px)").matches) {
    els.slip.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "center" });
  }
}

// ---------------------------------------------------------------- page wiring
let objectUrl = null;
function showSpecimen(source) {
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = typeof source === "string" ? null : URL.createObjectURL(source);
  els.specimen.src = objectUrl ?? source;
  els.specimen.alt = "The leaf being identified";
  els.specimen.hidden = false;
  els.dropEmpty.hidden = true;
  els.drop.classList.add("has-image");
}

function markExample(name) {
  for (const b of els.examples.querySelectorAll("button")) {
    b.setAttribute("aria-pressed", String(b.dataset.file === name));
  }
}

function buildExamples() {
  els.examples.replaceChildren(
    ...EXAMPLES.map(([file, caption]) => {
      const li = document.createElement("li");
      const b = document.createElement("button");
      b.type = "button";
      b.className = "example";
      b.dataset.file = file;
      b.setAttribute("aria-pressed", "false");
      const img = document.createElement("img");
      img.src = `examples/${file}`;
      img.alt = "";
      img.loading = "lazy";
      const cap = document.createElement("span");
      cap.textContent = caption;
      b.append(img, cap);
      b.addEventListener("click", () => {
        identify(`examples/${file}`, file);
        if (!matchMedia("(max-width: 760px)").matches) {
          els.drop.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "nearest" });
        }
      });
      li.append(b);
      return li;
    }),
  );
}

function buildClassList() {
  els.classList.replaceChildren(
    ...labels.map((l) => {
      const { plant, condition } = split(l);
      const li = document.createElement("li");
      li.textContent = `${plant}: ${condition.toLowerCase()}`;
      return li;
    }),
  );
}

function takeFile(input) {
  const f = input.files?.[0];
  input.value = ""; // allow picking the same file again
  if (f) identify(f);
}

els.choose.addEventListener("click", () => els.file.click());
els.file.addEventListener("change", () => takeFile(els.file));
els.camera.addEventListener("change", () => takeFile(els.camera));

// clicking the empty sheet opens the file picker (it's a <label>); once a leaf is shown, it doesn't
els.drop.addEventListener("click", (e) => { if (els.drop.classList.contains("has-image")) e.preventDefault(); });

for (const ev of ["dragenter", "dragover"]) {
  els.drop.addEventListener(ev, (e) => { e.preventDefault(); els.drop.classList.add("is-over"); });
}
for (const ev of ["dragleave", "drop"]) {
  els.drop.addEventListener(ev, (e) => { e.preventDefault(); els.drop.classList.remove("is-over"); });
}
els.drop.addEventListener("drop", (e) => {
  const f = [...(e.dataTransfer?.files ?? [])].find((x) => x.type.startsWith("image/")) ?? e.dataTransfer?.files?.[0];
  if (f) identify(f);
});
// pasting a screenshot or copied image also works
window.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files ?? [])].find((x) => x.type.startsWith("image/"));
  if (f) identify(f);
});

window.__identify = identify; // used by the automated test (window.__lastProbs/__lastMatch too)
init();
