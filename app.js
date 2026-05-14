"use strict";

const state = {
  model: "AR",
  p: 1,
  q: 1,
  d: 1,
  phis: [0.9, 0, 0],
  thetas: [0.5, 0, 0],
  n: 150,
  sigma: 1,
  seed: 461,
  horizon: 12,
  preset: "ar-pos",
};

const maxOrder = 3;
const maxLag = 36;
let latest = null;

const els = {
  modelTabs: document.querySelector("#modelTabs"),
  presetSelect: document.querySelector("#presetSelect"),
  orderControls: document.querySelector("#orderControls"),
  parameterControls: document.querySelector("#parameterControls"),
  sampleLength: document.querySelector("#sampleLength"),
  sampleLengthValue: document.querySelector("#sampleLengthValue"),
  sigma: document.querySelector("#sigma"),
  sigmaValue: document.querySelector("#sigmaValue"),
  seed: document.querySelector("#seed"),
  horizon: document.querySelector("#horizon"),
  horizonValue: document.querySelector("#horizonValue"),
  redrawNoiseBtn: document.querySelector("#redrawNoiseBtn"),
  randomizeBtn: document.querySelector("#randomizeBtn"),
  resetBtn: document.querySelector("#resetBtn"),
  exportBtn: document.querySelector("#exportBtn"),
  statusBadges: document.querySelector("#statusBadges"),
  modelFormula: document.querySelector("#modelFormula"),
  pathNote: document.querySelector("#pathNote"),
  acfNote: document.querySelector("#acfNote"),
  psiNote: document.querySelector("#psiNote"),
  diffNote: document.querySelector("#diffNote"),
  intuitionText: document.querySelector("#intuitionText"),
  numberSummary: document.querySelector("#numberSummary"),
  pathCanvas: document.querySelector("#pathCanvas"),
  acfCanvas: document.querySelector("#acfCanvas"),
  pacfCanvas: document.querySelector("#pacfCanvas"),
  psiCanvas: document.querySelector("#psiCanvas"),
  diffCanvas: document.querySelector("#diffCanvas"),
};

const presets = {
  "ar-pos": {
    model: "AR",
    p: 1,
    q: 1,
    d: 1,
    phis: [0.9, 0, 0],
    thetas: [0.5, 0, 0],
    n: 150,
    sigma: 1,
    seed: 461,
    horizon: 12,
  },
  "ar-neg": {
    model: "AR",
    p: 1,
    q: 1,
    d: 1,
    phis: [-0.9, 0, 0],
    thetas: [0.5, 0, 0],
    n: 150,
    sigma: 1,
    seed: 462,
    horizon: 12,
  },
  "ar2-cycle": {
    model: "AR",
    p: 2,
    q: 1,
    d: 1,
    phis: [1.5, -0.75, 0],
    thetas: [0.5, 0, 0],
    n: 150,
    sigma: 1,
    seed: 463,
    horizon: 18,
  },
  ma1: {
    model: "MA",
    p: 1,
    q: 1,
    d: 1,
    phis: [0.4, 0, 0],
    thetas: [0.5, 0, 0],
    n: 150,
    sigma: 1,
    seed: 464,
    horizon: 12,
  },
  arma11: {
    model: "ARMA",
    p: 1,
    q: 1,
    d: 1,
    phis: [0.65, 0, 0],
    thetas: [0.55, 0, 0],
    n: 150,
    sigma: 1,
    seed: 465,
    horizon: 16,
  },
  rw: {
    model: "ARIMA",
    p: 0,
    q: 0,
    d: 1,
    phis: [0, 0, 0],
    thetas: [0, 0, 0],
    n: 150,
    sigma: 1,
    seed: 466,
    horizon: 18,
  },
};

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function fmt(value, digits = 3) {
  if (!Number.isFinite(value)) return "n/a";
  const nearZero = Math.abs(value) < 1e-10 ? 0 : value;
  return nearZero.toFixed(digits).replace(/\.?0+$/, "");
}

function seededRandom(seed) {
  let s = Math.floor(seed) % 2147483647;
  if (s <= 0) s += 2147483646;
  return function random() {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

function gaussianFactory(seed, sigma) {
  const random = seededRandom(seed);
  let spare = null;
  return function gaussian() {
    if (spare !== null) {
      const value = spare;
      spare = null;
      return value * sigma;
    }
    const u = Math.max(random(), Number.EPSILON);
    const v = random();
    const mag = Math.sqrt(-2 * Math.log(u));
    spare = mag * Math.sin(2 * Math.PI * v);
    return mag * Math.cos(2 * Math.PI * v) * sigma;
  };
}

function rootsOfPolynomial(coeffs) {
  if (coeffs.length === 0) return [];
  if (coeffs.length === 1) {
    const phi = coeffs[0];
    return Math.abs(phi) < 1e-12 ? [] : [{ re: 1 / phi, im: 0, abs: Math.abs(1 / phi) }];
  }
  if (coeffs.length === 2) {
    const [a, b] = coeffs;
    if (Math.abs(b) < 1e-12) return rootsOfPolynomial([a]);
    const disc = a * a + 4 * b;
    if (disc >= 0) {
      const r1 = (-a + Math.sqrt(disc)) / (2 * b);
      const r2 = (-a - Math.sqrt(disc)) / (2 * b);
      return [
        { re: r1, im: 0, abs: Math.abs(r1) },
        { re: r2, im: 0, abs: Math.abs(r2) },
      ];
    }
    const re = -a / (2 * b);
    const im = Math.sqrt(-disc) / (2 * Math.abs(b));
    return [
      { re, im, abs: Math.hypot(re, im) },
      { re, im: -im, abs: Math.hypot(re, im) },
    ];
  }
  return null;
}

function isStationaryAR(phis) {
  const active = phis.filter((_, i) => i < state.p);
  if (active.length === 0) return true;
  const roots = rootsOfPolynomial(active);
  if (!roots) {
    return active.reduce((sum, value) => sum + Math.abs(value), 0) < 1;
  }
  return roots.every((root) => root.abs > 1 + 1e-8);
}

function isInvertibleMA(thetas) {
  const active = thetas.filter((_, i) => i < state.q);
  if (active.length === 0) return true;
  const roots = rootsOfPolynomial(active.map((theta) => -theta));
  if (!roots) {
    return active.reduce((sum, value) => sum + Math.abs(value), 0) < 1;
  }
  return roots.every((root) => root.abs > 1 + 1e-8);
}

function arPsiWeights(phis, count) {
  const psi = Array(count).fill(0);
  psi[0] = 1;
  for (let j = 1; j < count; j += 1) {
    let value = 0;
    for (let i = 1; i <= phis.length; i += 1) {
      if (j - i >= 0) value += phis[i - 1] * psi[j - i];
    }
    psi[j] = value;
  }
  return psi;
}

function armaPsiWeights(phis, thetas, count) {
  const psi = Array(count).fill(0);
  psi[0] = 1;
  for (let j = 1; j < count; j += 1) {
    let value = j <= thetas.length ? thetas[j - 1] : 0;
    for (let i = 1; i <= phis.length; i += 1) {
      if (j - i >= 0) value += phis[i - 1] * psi[j - i];
    }
    psi[j] = value;
  }
  return psi;
}

function activePhis() {
  return state.phis.slice(0, state.model === "MA" ? 0 : state.p);
}

function activeThetas() {
  return state.thetas.slice(0, state.model === "AR" ? 0 : state.q);
}

function simulateStationaryModel(shocks, phis, thetas, burn = 80) {
  const total = shocks.length;
  const x = Array(total).fill(0);
  for (let t = 0; t < total; t += 1) {
    let value = shocks[t];
    for (let i = 1; i <= phis.length; i += 1) {
      value += phis[i - 1] * (x[t - i] ?? 0);
    }
    for (let j = 1; j <= thetas.length; j += 1) {
      value += thetas[j - 1] * (shocks[t - j] ?? 0);
    }
    x[t] = value;
  }
  return x.slice(burn);
}

function integrate(series, d) {
  let current = series.slice();
  for (let k = 0; k < d; k += 1) {
    const next = [];
    let accumulator = 0;
    for (const value of current) {
      accumulator += value;
      next.push(accumulator);
    }
    current = next;
  }
  return current;
}

function difference(series, d) {
  let current = series.slice();
  for (let k = 0; k < d; k += 1) {
    const next = [];
    for (let i = 1; i < current.length; i += 1) {
      next.push(current[i] - current[i - 1]);
    }
    current = next;
  }
  return current;
}

function sampleAcf(series, lagMax) {
  const mean = series.reduce((a, b) => a + b, 0) / series.length;
  const denom = series.reduce((sum, value) => sum + (value - mean) ** 2, 0);
  return Array.from({ length: lagMax + 1 }, (_, lag) => {
    if (lag === 0) return 1;
    let num = 0;
    for (let i = lag; i < series.length; i += 1) {
      num += (series[i] - mean) * (series[i - lag] - mean);
    }
    return denom === 0 ? 0 : num / denom;
  });
}

function theoreticalAcf(phis, thetas, lagMax) {
  if (state.model === "AR" && state.p === 1) {
    const phi = phis[0] ?? 0;
    return Array.from({ length: lagMax + 1 }, (_, lag) => phi ** lag);
  }

  if (state.model === "MA") {
    const weights = [1, ...thetas];
    const denom = weights.reduce((sum, value) => sum + value * value, 0);
    return Array.from({ length: lagMax + 1 }, (_, lag) => {
      let num = 0;
      for (let i = 0; i + lag < weights.length; i += 1) {
        num += weights[i] * weights[i + lag];
      }
      return denom === 0 ? 0 : num / denom;
    });
  }

  const psi = armaPsiWeights(phis, thetas, 220);
  const denom = psi.reduce((sum, value) => sum + value * value, 0);
  return Array.from({ length: lagMax + 1 }, (_, lag) => {
    let num = 0;
    for (let i = 0; i + lag < psi.length; i += 1) {
      num += psi[i] * psi[i + lag];
    }
    return denom === 0 ? 0 : num / denom;
  });
}

function pacfFromAcf(acf, lagMax) {
  const pacf = [1];
  const phi = [];
  let variance = 1;
  for (let k = 1; k <= lagMax; k += 1) {
    let numerator = acf[k];
    for (let j = 1; j < k; j += 1) {
      numerator -= (phi[k - 1]?.[j] ?? 0) * acf[k - j];
    }
    const kappa = variance === 0 ? 0 : numerator / variance;
    phi[k] = [];
    for (let j = 1; j < k; j += 1) {
      phi[k][j] = (phi[k - 1]?.[j] ?? 0) - kappa * (phi[k - 1]?.[k - j] ?? 0);
    }
    phi[k][k] = kappa;
    pacf[k] = kappa;
    variance *= 1 - kappa * kappa;
    if (!Number.isFinite(variance) || variance <= 1e-8) variance = 1e-8;
  }
  return pacf;
}

function simulate() {
  const burn = 100;
  const extra = Math.max(maxLag + 10, state.horizon + 10);
  const total = state.n + burn + extra;
  const gaussian = gaussianFactory(state.seed, state.sigma);
  const shocks = Array.from({ length: total }, () => gaussian());
  const phis = activePhis();
  const thetas = activeThetas();
  let stationarySeries = simulateStationaryModel(shocks, phis, thetas, burn);
  let series = stationarySeries.slice(0, state.n);
  let diffSeries = [];

  if (state.model === "ARIMA") {
    const differenced = stationarySeries.slice(0, state.n);
    series = integrate(differenced, state.d);
    diffSeries = difference(series, state.d);
  } else {
    diffSeries = difference(series, 1);
  }

  const acf = sampleAcf(series, maxLag);
  const theoryAcf = state.model === "ARIMA" ? sampleAcf(diffSeries, maxLag) : theoreticalAcf(phis, thetas, maxLag);
  const pacf = pacfFromAcf(acf, maxLag);
  const psi = state.model === "MA"
    ? [1, ...thetas, ...Array(maxLag - thetas.length).fill(0)]
    : armaPsiWeights(phis, thetas, maxLag + 1);

  return {
    shocks: shocks.slice(burn, burn + state.n),
    series,
    diffSeries,
    acf,
    theoryAcf,
    pacf,
    psi,
    phis,
    thetas,
  };
}

function chartBounds(seriesList, yMin = null, yMax = null) {
  const values = seriesList.flat().filter(Number.isFinite);
  let min = yMin ?? Math.min(...values, 0);
  let max = yMax ?? Math.max(...values, 0);
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    min = -1;
    max = 1;
  }
  if (Math.abs(max - min) < 1e-8) {
    min -= 1;
    max += 1;
  }
  const pad = (max - min) * 0.12;
  return { min: min - pad, max: max + pad };
}

function setupCanvas(canvas) {
  const ctx = canvas.getContext("2d");
  const ratio = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(320, Math.round(rect.width * ratio));
  canvas.height = Math.round((canvas.classList.contains("short") ? 260 : rect.width > 700 ? 340 : 300) * ratio);
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { ctx, width: canvas.width / ratio, height: canvas.height / ratio };
}

function drawAxes(ctx, width, height, bounds, xMax, label = "") {
  const pad = { left: 48, right: 16, top: 16, bottom: 34 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = "#d9e0e5";
  ctx.lineWidth = 1;
  ctx.font = "12px system-ui, sans-serif";
  ctx.fillStyle = "#5b6570";

  for (let i = 0; i <= 4; i += 1) {
    const y = pad.top + (plotH * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    const value = bounds.max - ((bounds.max - bounds.min) * i) / 4;
    ctx.fillText(fmt(value, 2), 6, y + 4);
  }

  const zeroY = pad.top + ((bounds.max - 0) / (bounds.max - bounds.min)) * plotH;
  if (zeroY >= pad.top && zeroY <= pad.top + plotH) {
    ctx.strokeStyle = "#96a3af";
    ctx.beginPath();
    ctx.moveTo(pad.left, zeroY);
    ctx.lineTo(width - pad.right, zeroY);
    ctx.stroke();
  }

  ctx.strokeStyle = "#9aa6b2";
  ctx.strokeRect(pad.left, pad.top, plotW, plotH);
  ctx.fillStyle = "#5b6570";
  ctx.fillText("0", pad.left - 3, height - 11);
  ctx.fillText(String(xMax), width - pad.right - 22, height - 11);
  if (label) ctx.fillText(label, pad.left + plotW / 2 - label.length * 3, height - 11);

  const xScale = (index, len) => pad.left + (index / Math.max(1, len - 1)) * plotW;
  const yScale = (value) => pad.top + ((bounds.max - value) / (bounds.max - bounds.min)) * plotH;
  return { xScale, yScale, pad, plotW, plotH };
}

function drawLineChart(canvas, seriesList, options = {}) {
  const { ctx, width, height } = setupCanvas(canvas);
  const bounds = chartBounds(seriesList, options.yMin, options.yMax);
  const len = Math.max(...seriesList.map((series) => series.length));
  const scales = drawAxes(ctx, width, height, bounds, len - 1, options.label ?? "time");
  const colors = options.colors ?? ["#245f9d", "#b13d49", "#1c7c64"];

  seriesList.forEach((series, idx) => {
    ctx.strokeStyle = colors[idx % colors.length];
    ctx.lineWidth = idx === 0 ? 1.8 : 1.5;
    ctx.beginPath();
    series.forEach((value, i) => {
      const x = scales.xScale(i, len);
      const y = scales.yScale(value);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
}

function drawBarChart(canvas, seriesList, options = {}) {
  const { ctx, width, height } = setupCanvas(canvas);
  const bounds = chartBounds(seriesList, options.yMin ?? -1, options.yMax ?? 1);
  const len = Math.max(...seriesList.map((series) => series.length));
  const scales = drawAxes(ctx, width, height, bounds, len - 1, options.label ?? "lag");
  const colors = options.colors ?? ["#245f9d", "#b13d49"];
  const barW = Math.max(2, scales.plotW / (len * 2.2));
  const zero = scales.yScale(0);

  seriesList.forEach((series, idx) => {
    ctx.strokeStyle = colors[idx % colors.length];
    ctx.fillStyle = colors[idx % colors.length];
    series.forEach((value, i) => {
      const x = scales.xScale(i, len);
      const y = scales.yScale(value);
      if (idx === 0) {
        ctx.fillRect(x - barW / 2, Math.min(y, zero), barW, Math.max(1, Math.abs(y - zero)));
      } else {
        ctx.beginPath();
        ctx.arc(x, y, 2.6, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  });
}

function formulaText() {
  const phiText = state.phis.slice(0, state.p).map((v, i) => `${fmt(v)}x[t-${i + 1}]`).join(" + ");
  const thetaText = state.thetas.slice(0, state.q).map((v, i) => `${fmt(v)}w[t-${i + 1}]`).join(" + ");
  if (state.model === "AR") return `x[t] = ${phiText || "0"} + w[t]`;
  if (state.model === "MA") return `x[t] = w[t]${thetaText ? " + " + thetaText : ""}`;
  if (state.model === "ARMA") return `x[t] = ${phiText || "0"} + w[t]${thetaText ? " + " + thetaText : ""}`;
  return `(1-B)^${state.d} x[t] = ${phiText || "0"} + w[t]${thetaText ? " + " + thetaText : ""}`;
}

function renderControls() {
  els.orderControls.innerHTML = "";
  const needsP = state.model === "AR" || state.model === "ARMA" || state.model === "ARIMA";
  const needsQ = state.model === "MA" || state.model === "ARMA" || state.model === "ARIMA";
  const needsD = state.model === "ARIMA";

  if (needsP) addRange(els.orderControls, "p", "AR order p", 0, maxOrder, 1, state.p);
  if (needsQ) addRange(els.orderControls, "q", "MA order q", 0, maxOrder, 1, state.q);
  if (needsD) addRange(els.orderControls, "d", "Difference order d", 1, 2, 1, state.d);
  if (!needsP && !needsQ && !needsD) els.orderControls.textContent = "No order controls for this model.";

  els.parameterControls.innerHTML = "";
  if (needsP) {
    for (let i = 0; i < state.p; i += 1) {
      addRange(els.parameterControls, `phi${i}`, `φ${i + 1}`, -1.8, 1.8, 0.05, state.phis[i]);
    }
  }
  if (needsQ) {
    for (let i = 0; i < state.q; i += 1) {
      addRange(els.parameterControls, `theta${i}`, `θ${i + 1}`, -1.8, 1.8, 0.05, state.thetas[i]);
    }
  }
  if (els.parameterControls.children.length === 0) {
    els.parameterControls.textContent = "White-noise random walk: no AR/MA coefficients.";
  }
}

function addRange(parent, id, label, min, max, step, value) {
  const wrapper = document.createElement("label");
  wrapper.className = "field";
  wrapper.innerHTML = `
    <span>${label} <strong>${fmt(Number(value), step < 1 ? 2 : 0)}</strong></span>
    <input data-control="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${value}">
  `;
  parent.appendChild(wrapper);
}

function renderStatus(data) {
  const badges = [];
  const stationary = state.model === "MA" ? true : isStationaryAR(data.phis);
  const invertible = state.model === "AR" ? true : isInvertibleMA(data.thetas);

  if (state.model === "ARIMA") {
    badges.push({ text: `I(${state.d}) nonstationary level`, kind: "warn" });
    badges.push({ text: stationary ? "differenced ARMA stable" : "differenced AR unstable", kind: stationary ? "good" : "bad" });
  } else {
    badges.push({ text: stationary ? "stationary / causal" : "not stationary", kind: stationary ? "good" : "bad" });
  }
  badges.push({ text: invertible ? "invertible MA side" : "non-invertible MA side", kind: invertible ? "good" : "warn" });
  badges.push({ text: `${state.n} points, seed ${state.seed}`, kind: "info" });

  els.statusBadges.innerHTML = badges.map((badge) => `<span class="badge ${badge.kind}">${badge.text}</span>`).join("");
  els.modelFormula.textContent = formulaText();
}

function renderLessons(data) {
  const modelLessons = {
    AR: [
      "AR says today depends recursively on past values. φ close to +1 creates persistence and smooth runs.",
      "φ negative flips signs across adjacent periods, so the path becomes more alternating and choppy.",
      "Causal representation: x_t is an infinite weighted sum of present and past shocks; ψ weights show memory decay.",
    ],
    MA: [
      "MA says today is a finite blend of current and past shocks. It is always stationary.",
      "The ACF cuts off after lag q because shocks stop overlapping after q periods.",
      "Invertibility means shocks can be recovered from present and past observations.",
    ],
    ARMA: [
      "ARMA combines finite shock memory with recursive persistence.",
      "Its ACF usually tails off like AR, while θ changes the short-lag shape.",
      "Use ψ weights to see how one shock propagates through the whole future path.",
    ],
    ARIMA: [
      "ARIMA models a nonstationary level by making its d-th difference an ARMA process.",
      "The differencing panel shows why ∇x_t or ∇²x_t can look stable while x_t wanders.",
      "Forecast uncertainty grows faster in integrated models because shocks accumulate into the level.",
    ],
  };

  els.intuitionText.innerHTML = `
    <p><strong>中文直觉：</strong>${chineseIntuition()}</p>
    <ul>${modelLessons[state.model].map((item) => `<li>${item}</li>`).join("")}</ul>
  `;

  const mean = data.series.reduce((a, b) => a + b, 0) / data.series.length;
  const variance = data.series.reduce((sum, value) => sum + (value - mean) ** 2, 0) / data.series.length;
  const psiEnergy = data.psi.reduce((sum, value) => sum + value * value, 0);
  els.numberSummary.innerHTML = `
    <dt>mean(x)</dt><dd>${fmt(mean)}</dd>
    <dt>var(x)</dt><dd>${fmt(variance)}</dd>
    <dt>acf(1)</dt><dd>${fmt(data.acf[1])}</dd>
    <dt>acf(12)</dt><dd>${fmt(data.acf[12])}</dd>
    <dt>Σψ²</dt><dd>${fmt(psiEnergy)}</dd>
    <dt>horizon</dt><dd>${state.horizon}</dd>
  `;
}

function chineseIntuition() {
  if (state.model === "AR") return "AR 的核心是“过去的 x 会递归传到现在”。看 ψ weights 是否衰减，就能看出 shock 的影响会不会慢慢消失。";
  if (state.model === "MA") return "MA 的核心是“只记得有限几个过去 shock”。所以 q 之后 ACF 截尾，这是识别 MA 阶数的最重要图像信号。";
  if (state.model === "ARMA") return "ARMA 同时有 AR 的长期递归和 MA 的短期 shock 修饰，所以 ACF 往往不会截尾，但前几个 lag 会被 θ 明显改变。";
  return "ARIMA 的核心是“原序列不平稳，但差分后可以用 ARMA”。看原图和差分图的对比，就能理解 integrated 的 I。";
}

function renderCharts(data) {
  const acfToPlot = data.acf.slice(0, maxLag + 1);
  const theoryToPlot = data.theoryAcf.slice(0, maxLag + 1);
  const pacfToPlot = data.pacf.slice(0, maxLag + 1);
  const psiToPlot = data.psi.slice(0, maxLag + 1);
  drawLineChart(els.pathCanvas, [data.series], { label: "time" });
  drawBarChart(els.acfCanvas, [acfToPlot, theoryToPlot], { yMin: -1, yMax: 1, label: "lag" });
  drawBarChart(els.pacfCanvas, [pacfToPlot], { yMin: -1, yMax: 1, label: "lag" });
  drawBarChart(els.psiCanvas, [psiToPlot], { label: "j" });

  if (state.model === "ARIMA") {
    drawLineChart(els.diffCanvas, [data.series, data.diffSeries], { label: "time", colors: ["#b13d49", "#1c7c64"] });
  } else {
    drawLineChart(els.diffCanvas, [data.series, difference(data.series, 1)], { label: "time", colors: ["#245f9d", "#1c7c64"] });
  }
}

function renderNotes() {
  els.pathNote.textContent = state.model === "ARIMA" ? "level series" : "stationary series";
  els.acfNote.textContent = state.model === "MA" ? "blue sample, red theoretical cut-off" : "blue sample, red model reference";
  els.psiNote.textContent = state.model === "MA" ? "finite shock memory" : "shock propagation";
  els.diffNote.textContent = state.model === "ARIMA" ? "red level, green differenced" : "blue x, green first difference";
}

function syncInputs() {
  els.sampleLength.value = String(state.n);
  els.sampleLengthValue.textContent = state.n;
  els.sigma.value = String(state.sigma);
  els.sigmaValue.textContent = fmt(state.sigma, 1);
  els.seed.value = String(state.seed);
  els.horizon.value = String(state.horizon);
  els.horizonValue.textContent = state.horizon;
  els.presetSelect.value = state.preset;
  els.modelTabs.querySelectorAll("button").forEach((button) => {
    const active = button.dataset.model === state.model;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
  });
}

function render() {
  state.p = clamp(Number(state.p), 0, maxOrder);
  state.q = clamp(Number(state.q), 0, maxOrder);
  state.d = clamp(Number(state.d), 1, 2);
  syncInputs();
  renderControls();
  latest = simulate();
  renderStatus(latest);
  renderNotes();
  renderLessons(latest);
  renderCharts(latest);
}

function applyPreset(name) {
  const preset = presets[name] ?? presets["ar-pos"];
  Object.assign(state, structuredClone(preset), { preset: name });
  render();
}

function updateFromControl(id, value) {
  const numeric = Number(value);
  if (id === "p") state.p = numeric;
  else if (id === "q") state.q = numeric;
  else if (id === "d") state.d = numeric;
  else if (id.startsWith("phi")) state.phis[Number(id.replace("phi", ""))] = numeric;
  else if (id.startsWith("theta")) state.thetas[Number(id.replace("theta", ""))] = numeric;
  state.preset = "custom";
  render();
}

function randomize() {
  const random = seededRandom(state.seed + Date.now());
  if (state.model !== "MA") {
    state.p = state.model === "ARIMA" ? Math.floor(random() * 3) : 1 + Math.floor(random() * 3);
    state.phis = state.phis.map(() => Number((random() * 1.4 - 0.7).toFixed(2)));
  }
  if (state.model !== "AR") {
    state.q = state.model === "ARIMA" ? Math.floor(random() * 3) : 1 + Math.floor(random() * 3);
    state.thetas = state.thetas.map(() => Number((random() * 1.6 - 0.8).toFixed(2)));
  }
  state.seed = 1 + Math.floor(random() * 999999);
  state.preset = "custom";
  render();
}

function exportCsv() {
  if (!latest) return;
  const rows = [["t", "shock_w", "x", "differenced"]];
  for (let i = 0; i < latest.series.length; i += 1) {
    rows.push([
      i,
      fmt(latest.shocks[i] ?? 0, 6),
      fmt(latest.series[i] ?? 0, 6),
      fmt(latest.diffSeries[i] ?? "", 6),
    ]);
  }
  const csv = rows.map((row) => row.join(",")).join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${state.model.toLowerCase()}-simulation.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

els.modelTabs.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-model]");
  if (!button) return;
  state.model = button.dataset.model;
  state.preset = "custom";
  if (state.model === "MA") state.p = 0;
  if (state.model === "AR") state.q = 0;
  if (state.model === "ARIMA") state.d = Math.max(1, state.d);
  render();
});

els.presetSelect.addEventListener("change", (event) => applyPreset(event.target.value));

document.addEventListener("input", (event) => {
  const control = event.target.dataset.control;
  if (control) updateFromControl(control, event.target.value);
});

els.sampleLength.addEventListener("input", (event) => {
  state.n = Number(event.target.value);
  render();
});

els.sigma.addEventListener("input", (event) => {
  state.sigma = Number(event.target.value);
  render();
});

els.seed.addEventListener("input", (event) => {
  state.seed = Number(event.target.value) || 1;
  render();
});

els.horizon.addEventListener("input", (event) => {
  state.horizon = Number(event.target.value);
  render();
});

els.redrawNoiseBtn.addEventListener("click", () => {
  state.seed = (Number(state.seed) || 1) + 1;
  render();
});

els.randomizeBtn.addEventListener("click", randomize);
els.resetBtn.addEventListener("click", () => applyPreset(state.preset === "custom" ? "ar-pos" : state.preset));
els.exportBtn.addEventListener("click", exportCsv);
window.addEventListener("resize", render);

render();
