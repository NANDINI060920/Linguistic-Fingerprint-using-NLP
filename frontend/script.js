// ============================================================================
// Linguistic Fingerprinting — frontend logic
// Talks to the Flask API at API_BASE. Renders prediction results and a
// radial "fingerprint" diagram built directly from the returned z-scores.
// ============================================================================

const API_BASE = "http://127.0.0.1:5000";

const els = {
  textInput: document.getElementById("textInput"),
  wordCount: document.getElementById("wordCount"),
  analyzeBtn: document.getElementById("analyzeBtn"),
  sampleBtn: document.getElementById("sampleBtn"),
  errorBox: document.getElementById("errorBox"),
  emptyState: document.getElementById("emptyState"),
  resultContent: document.getElementById("resultContent"),
  verdictName: document.getElementById("verdictName"),
  confidenceBar: document.getElementById("confidenceBar"),
  confidenceValue: document.getElementById("confidenceValue"),
  scoreList: document.getElementById("scoreList"),
  fingerprintSvg: document.getElementById("fingerprintSvg"),
  fingerprintPlaceholder: document.getElementById("fingerprintPlaceholder"),
  featureLegend: document.getElementById("featureLegend"),
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
};

const SAMPLE_TEXTS = [
  "I ain't never been one to trust a fella who won't look you in the eye when he's shaking your hand. My pa taught me that, and he was right about most things, except maybe mules, which he never did understand no matter how many he owned.",
  "It was a truth she had long suspected, though never openly declared, that the affections of a gentleman so amiable in company were seldom to be trusted in matters of real consequence, whatever assurances he might offer to the contrary.",
  "The rain hadn't stopped in two days. I sat by the window with the lights off, watching the street for a car that wasn't coming. Nobody tells you the waiting is the worst part. You learn that on your own, eventually.",
];

// -------------------------- word count + validation ------------------------
els.textInput.addEventListener("input", () => {
  const words = els.textInput.value.trim().split(/\s+/).filter(Boolean);
  els.wordCount.textContent = `${words.length} word${words.length === 1 ? "" : "s"}`;
  hideError();
});

els.sampleBtn.addEventListener("click", () => {
  const pick = SAMPLE_TEXTS[Math.floor(Math.random() * SAMPLE_TEXTS.length)];
  els.textInput.value = pick;
  els.textInput.dispatchEvent(new Event("input"));
});

els.analyzeBtn.addEventListener("click", runAnalysis);

// -------------------------- backend health check ----------------------------
async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/api/health`);
    if (!res.ok) throw new Error();
    els.statusDot.classList.add("online");
    els.statusText.textContent = "backend connected";
  } catch (e) {
    els.statusDot.classList.add("offline");
    els.statusText.textContent = "backend offline — run app.py";
  }
}
checkHealth();

// -------------------------- main analyze flow -------------------------------
async function runAnalysis() {
  const text = els.textInput.value.trim();
  hideError();

  if (text.split(/\s+/).filter(Boolean).length < 20) {
    showError("Please enter at least ~20 words for a reliable reading.");
    return;
  }

  setLoading(true);
  try {
    const res = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    if (!res.ok) {
      showError(data.error || "Something went wrong analyzing this text.");
      return;
    }
    renderResult(data);
  } catch (err) {
    showError("Couldn't reach the backend. Is app.py running on port 5000?");
  } finally {
    setLoading(false);
  }
}

function setLoading(isLoading) {
  els.analyzeBtn.disabled = isLoading;
  els.analyzeBtn.textContent = isLoading ? "Analyzing…" : "Analyze specimen";
}

function showError(msg) {
  els.errorBox.textContent = msg;
  els.errorBox.classList.remove("hidden");
}
function hideError() {
  els.errorBox.classList.add("hidden");
}

// -------------------------- rendering ---------------------------------------
function renderResult(data) {
  els.emptyState.classList.add("hidden");
  els.resultContent.classList.remove("hidden");

  els.verdictName.textContent = data.prediction.author_name;
  const conf = data.prediction.confidence;
  els.confidenceBar.style.width = `${conf}%`;
  els.confidenceValue.textContent = `${conf}%`;

  els.scoreList.innerHTML = "";
  data.all_scores.forEach((s, i) => {
    const row = document.createElement("div");
    row.className = "score-row" + (i === 0 ? " top" : "");
    row.innerHTML = `
      <span class="score-name">${s.author_name}</span>
      <span class="score-pct">${s.confidence}%</span>
      <div class="score-track"><div class="score-fill" style="width:${s.confidence}%"></div></div>
    `;
    els.scoreList.appendChild(row);
  });

  renderFingerprint(data.features);
}

function renderFeatureLegend(features) {
  els.featureLegend.innerHTML = "";
  features.forEach((f) => {
    const item = document.createElement("div");
    item.className = "legend-item";
    const zClass = f.z_score > 0.3 ? "pos" : f.z_score < -0.3 ? "neg" : "";
    const sign = f.z_score > 0 ? "+" : "";
    item.innerHTML = `<span class="k">${f.label}</span><span class="v ${zClass}">${f.value} (${sign}${f.z_score}σ)</span>`;
    els.featureLegend.appendChild(item);
  });
}

// Draws concentric, hand-perturbed rings — one per stylometric feature —
// where the ring's "wobble" amplitude is driven by how many standard
// deviations (z-score) this specimen sits from the training population
// mean on that feature. Visually reads as a fingerprint; every ridge is
// literally generated from the text's own measured style.
function renderFingerprint(features) {
  els.fingerprintPlaceholder.classList.add("hidden");
  renderFeatureLegend(features);

  const svg = els.fingerprintSvg;
  svg.innerHTML = "";
  const cx = 200, cy = 200;
  const baseRadiusStart = 40;
  const ringGap = 24;

  const ns = "http://www.w3.org/2000/svg";

  // center point marker
  const center = document.createElementNS(ns, "circle");
  center.setAttribute("cx", cx);
  center.setAttribute("cy", cy);
  center.setAttribute("r", 3);
  center.setAttribute("fill", "#45b3a3");
  svg.appendChild(center);

  features.forEach((f, idx) => {
    const baseRadius = baseRadiusStart + idx * ringGap;
    const z = Math.max(-3, Math.min(3, f.z_score));
    const amplitude = 3 + Math.abs(z) * 6;
    const frequency = 5 + idx * 2; // varies per ring so rings look organic, not concentric circles
    const phase = idx * 0.7;

    const points = [];
    const steps = 140;
    for (let i = 0; i <= steps; i++) {
      const theta = (i / steps) * Math.PI * 2;
      const r = baseRadius + amplitude * Math.sin(frequency * theta + phase);
      const x = cx + r * Math.cos(theta);
      const y = cy + r * Math.sin(theta);
      points.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    }

    const path = document.createElementNS(ns, "polygon");
    path.setAttribute("points", points.join(" "));
    path.setAttribute("fill", "none");

    const strong = Math.abs(z) > 1.2;
    path.setAttribute("stroke", strong ? "#c1584c" : "#45b3a3");
    path.setAttribute("stroke-width", strong ? 1.6 : 1.1);
    path.setAttribute("stroke-opacity", (0.85 - idx * 0.08).toFixed(2));
    path.setAttribute("stroke-linejoin", "round");
    svg.appendChild(path);
  });
}
