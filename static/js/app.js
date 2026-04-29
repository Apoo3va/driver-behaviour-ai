/**
 * app.js — Driver Behaviour Predictor UI Logic
 * Handles: slider generation, scenario presets, API calls, result rendering
 */

/* ── Feature metadata injected from Flask ─────────────── */
const FEATURE_META  = JSON.parse(document.getElementById('feature-meta-json').textContent);
const FEATURE_ORDER = JSON.parse(document.getElementById('feature-order-json').textContent);

/* ── Scenario presets ─────────────────────────────────── */
const SCENARIOS = {
  safe: {
    speed_kmph      : 55,
    accel_x         : 0.35,
    accel_y         : 0.2,
    brake_pressure  : 15,
    steering_angle  : 2,
    throttle        : 45,
    lane_deviation  : 0.2,
    phone_usage     : 0.0,
    headway_distance: 40,
    reaction_time   : 0.7,
  },
  aggressive: {
    speed_kmph      : 138,
    accel_x         : 0.92,
    accel_y         : 0.85,
    brake_pressure  : 68,
    steering_angle  : 52,
    throttle        : 95,
    lane_deviation  : 2.6,
    phone_usage     : 0.05,
    headway_distance: 5,
    reaction_time   : 0.55,
  },
  distracted: {
    speed_kmph      : 62,
    accel_x         : 0.45,
    accel_y         : 0.38,
    brake_pressure  : 12,
    steering_angle  : 8,
    throttle        : 48,
    lane_deviation  : 2.3,
    phone_usage     : 0.92,
    headway_distance: 12,
    reaction_time   : 2.3,
  },
};

/* ── Build feature slider UI ─────────────────────────── */
function buildFeatureGrid() {
  const grid = document.getElementById('features-grid');
  grid.innerHTML = '';

  FEATURE_ORDER.forEach(key => {
    const meta = FEATURE_META[key];
    if (!meta) return;

    const item = document.createElement('div');
    item.className = 'feature-item';

    item.innerHTML = `
      <div class="feature-header">
        <label class="feature-label" for="slider-${key}">${meta.label}</label>
        <span class="feature-value-display" id="val-${key}">
          ${meta.default}<small style="font-size:.7rem;color:var(--text-muted);margin-left:2px">${meta.unit}</small>
        </span>
      </div>
      <input
        type="range"
        id="slider-${key}"
        name="${key}"
        min="${meta.min}"
        max="${meta.max}"
        step="${meta.step}"
        value="${meta.default}"
        aria-label="${meta.label}"
      />
      <input
        type="number"
        class="feature-number"
        id="num-${key}"
        min="${meta.min}"
        max="${meta.max}"
        step="${meta.step}"
        value="${meta.default}"
        aria-label="${meta.label} value"
      />
    `;

    grid.appendChild(item);

    /* Keep slider ↔ number input in sync */
    const slider = document.getElementById(`slider-${key}`);
    const numIn  = document.getElementById(`num-${key}`);
    const valDis = document.getElementById(`val-${key}`);

    const updateDisplay = (v) => {
      const num = parseFloat(v);
      valDis.innerHTML = `${num.toFixed(getDecimals(meta.step))}<small style="font-size:.7rem;color:var(--text-muted);margin-left:2px">${meta.unit}</small>`;
      colorSlider(slider, meta.min, meta.max, num);
    };

    slider.addEventListener('input', () => {
      numIn.value = slider.value;
      updateDisplay(slider.value);
    });

    numIn.addEventListener('input', () => {
      const clamped = Math.min(meta.max, Math.max(meta.min, parseFloat(numIn.value) || 0));
      slider.value = clamped;
      updateDisplay(clamped);
    });

    updateDisplay(meta.default);
  });
}

function getDecimals(step) {
  const s = step.toString();
  return s.includes('.') ? s.split('.')[1].length : 0;
}

function colorSlider(slider, min, max, val) {
  const pct = ((val - min) / (max - min)) * 100;
  slider.style.background = `linear-gradient(90deg, var(--accent-blue) ${pct}%, rgba(255,255,255,0.1) ${pct}%)`;
}

/* ── Collect current values ───────────────────────────── */
function getValues() {
  const vals = {};
  FEATURE_ORDER.forEach(key => {
    vals[key] = parseFloat(document.getElementById(`num-${key}`).value) || 0;
  });
  return vals;
}

/* ── Set values (scenario / random) ──────────────────── */
function setValues(vals) {
  FEATURE_ORDER.forEach(key => {
    if (vals[key] === undefined) return;
    const meta   = FEATURE_META[key];
    const slider = document.getElementById(`slider-${key}`);
    const numIn  = document.getElementById(`num-${key}`);
    const valDis = document.getElementById(`val-${key}`);
    const v      = parseFloat(vals[key]);
    slider.value = v;
    numIn.value  = v;
    valDis.innerHTML = `${v.toFixed(getDecimals(meta.step))}<small style="font-size:.7rem;color:var(--text-muted);margin-left:2px">${meta.unit}</small>`;
    colorSlider(slider, meta.min, meta.max, v);
  });
}

/* ── Random values ────────────────────────────────────── */
function randomValues() {
  const vals = {};
  FEATURE_ORDER.forEach(key => {
    const m = FEATURE_META[key];
    vals[key] = parseFloat((Math.random() * (m.max - m.min) + m.min).toFixed(getDecimals(m.step)));
  });
  setValues(vals);
}

/* ── Reset to defaults ────────────────────────────────── */
function resetValues() {
  const vals = {};
  FEATURE_ORDER.forEach(key => { vals[key] = FEATURE_META[key].default; });
  setValues(vals);
}

/* ── Predict API call ─────────────────────────────────── */
async function predict() {
  const btn = document.getElementById('btn-predict');
  btn.classList.add('loading');
  btn.disabled = true;

  try {
    const response = await fetch('/predict', {
      method : 'POST',
      headers: { 'Content-Type': 'application/json' },
      body   : JSON.stringify(getValues()),
    });

    const data = await response.json();
    if (!data.success) throw new Error(data.error || 'Prediction failed');

    renderResult(data);
    updateSummary(getValues());
  } catch (err) {
    showToast('⚠️  ' + err.message, true);
  } finally {
    btn.classList.remove('loading');
    btn.disabled = false;
  }
}

/* ── Render prediction result ─────────────────────────── */
function renderResult(data) {
  const { prediction, confidence, probabilities, meta } = data;

  /* Show result section */
  document.getElementById('result-placeholder').hidden = true;
  const content = document.getElementById('result-content');
  content.hidden = false;
  content.style.animation = 'none';
  requestAnimationFrame(() => { content.style.animation = ''; });

  /* Colour card based on class */
  const card = document.getElementById('result-card');
  card.className = 'result-card glass-card state-' + prediction.toLowerCase();

  /* Icon + label */
  document.getElementById('result-icon').textContent    = meta.icon || '🔵';
  document.getElementById('result-label').textContent   = prediction;
  document.getElementById('result-icon-wrap').style.background = meta.gradient || 'rgba(255,255,255,0.08)';
  document.getElementById('result-icon-wrap').style.boxShadow  = `0 0 24px ${meta.color}44`;

  /* Confidence bar */
  document.getElementById('confidence-value').textContent = confidence.toFixed(1) + '%';
  document.getElementById('confidence-bar').style.width   = confidence + '%';
  document.getElementById('confidence-bar').style.background =
    `linear-gradient(90deg, ${meta.color}99, ${meta.color})`;

  /* Meta */
  document.getElementById('meta-risk').textContent = meta.risk || '—';
  document.getElementById('meta-desc').textContent = meta.description || '—';

  /* Advice */
  document.getElementById('advice-text').textContent = meta.advice || '';

  /* Probability bars */
  renderProbBars(probabilities, prediction);

  showToast(`✅  Prediction: ${prediction}  (${confidence.toFixed(1)}% confidence)`);
}

/* ── Probability bars ─────────────────────────────────── */
function renderProbBars(probabilities, predicted) {
  const container = document.getElementById('prob-bars');
  container.innerHTML = '';

  const sorted = Object.entries(probabilities)
    .sort(([,a],[,b]) => b - a);

  sorted.forEach(([cls, pct]) => {
    const row = document.createElement('div');
    row.className = `prob-row prob-${cls.toLowerCase()}`;

    row.innerHTML = `
      <div class="prob-header">
        <span class="prob-name">${cls}${cls === predicted ? ' ✓' : ''}</span>
        <span class="prob-pct">${pct.toFixed(1)}%</span>
      </div>
      <div class="prob-track">
        <div class="prob-fill" style="width:0%"></div>
      </div>
    `;
    container.appendChild(row);

    /* Animate bar */
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        row.querySelector('.prob-fill').style.width = pct + '%';
      });
    });
  });
}

/* ── Input summary table ──────────────────────────────── */
function updateSummary(vals) {
  const grid = document.getElementById('summary-grid');
  grid.innerHTML = '';

  FEATURE_ORDER.forEach(key => {
    const meta = FEATURE_META[key];
    const v    = parseFloat(vals[key]);
    const item = document.createElement('div');
    item.className = 'summary-item';
    item.innerHTML = `
      <div class="summary-feat">${meta.label}</div>
      <div class="summary-val">${v.toFixed(getDecimals(meta.step))}<span class="summary-unit">${meta.unit}</span></div>
    `;
    grid.appendChild(item);
  });
}

/* ── Toast notification ───────────────────────────────── */
let toastTimer;
function showToast(msg, isError = false) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.className   = 'toast show' + (isError ? ' error' : '');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.className = 'toast'; }, 3200);
}

/* ── Load model info ──────────────────────────────────── */
async function loadModelInfo() {
  try {
    const res  = await fetch('/model-info');
    const info = await res.json();
    document.getElementById('badge-model-type').textContent  = info.model_type;
    document.getElementById('badge-accuracy').textContent   = 'Acc: ' + (info.metrics.accuracy * 100).toFixed(2) + '%';
    document.getElementById('badge-f1').textContent         = 'F1: ' + (info.metrics.f1_score * 100).toFixed(2) + '%';
  } catch {
    document.getElementById('badge-model-type').textContent = 'Model ready';
  }
}

/* ── Event wiring ─────────────────────────────────────── */
document.getElementById('predict-form').addEventListener('submit', e => {
  e.preventDefault();
  predict();
});

document.getElementById('btn-reset').addEventListener('click', () => {
  resetValues();
  showToast('↺  Reset to defaults');
});

document.getElementById('btn-random').addEventListener('click', () => {
  randomValues();
  showToast('🎲  Random values generated');
});

document.querySelectorAll('.scenario-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const scenario = btn.dataset.scenario;
    setValues(SCENARIOS[scenario]);
    showToast(`Loaded: ${scenario.charAt(0).toUpperCase() + scenario.slice(1)} scenario`);
  });
});

/* ── Init ─────────────────────────────────────────────── */
buildFeatureGrid();
loadModelInfo();
