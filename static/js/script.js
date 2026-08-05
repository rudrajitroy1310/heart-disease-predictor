(function () {
  "use strict";

  /* ============================================================
     ECG waveform generator
     Produces an SVG path string made of repeating PQRST beats.
     Used for both the calm hero strip and the risk-reactive
     result monitor (speed / amplitude / jitter scale with risk).
     ============================================================ */
  function beatShape(width, amp, jitter) {
    // Fractions of [0,1] across one beat's width, and signed amplitude
    // fractions (negative = upward peak, since SVG y grows downward).
    const base = [
      [0.00, 0], [0.14, 0],
      [0.18, -0.12], [0.22, 0],           // P wave
      [0.30, 0],
      [0.335, 0.10], [0.36, -1.00], [0.385, 0.42], [0.41, -0.14], [0.44, 0], // QRS
      [0.56, 0],
      [0.62, -0.22], [0.70, -0.05], [0.74, 0],  // T wave
      [1.00, 0],
    ];
    const jr = () => (jitter ? (Math.random() - 0.5) * jitter : 0);
    return base.map(([fx, fy]) => {
      const x = fx * width;
      const y = fy === 0 ? jr() * 0.4 : fy * amp + jr() * amp * 0.15;
      return [x, y];
    });
  }

  function buildEcgPath(totalWidth, beatWidth, midY, amp, jitter) {
    const beats = Math.ceil(totalWidth / beatWidth);
    let d = `M 0 ${midY}`;
    for (let i = 0; i < beats; i++) {
      const offsetX = i * beatWidth;
      const pts = beatShape(beatWidth, amp, jitter);
      pts.forEach(([x, y]) => {
        d += ` L ${(offsetX + x).toFixed(1)} ${(midY + y).toFixed(1)}`;
      });
    }
    return d;
  }

  function renderHeroEcg() {
    const path = document.getElementById("heroEcgPath");
    if (!path) return;
    // Draw two full loops back to back (2400 wide) so translateX(-50%) is seamless.
    const beatWidth = 200; // 1200 / 6 beats per screen
    const d = buildEcgPath(2400, beatWidth, 60, 42, 0);
    path.setAttribute("d", d);
  }

  const RISK_PROFILES = {
    low:      { beatWidth: 220, amp: 46, jitter: 0 },
    moderate: { beatWidth: 150, amp: 56, jitter: 6 },
    high:     { beatWidth: 95,  amp: 68, jitter: 16 },
  };

  function renderResultEcg(riskKey) {
    const path = document.getElementById("resultEcgPath");
    if (!path) return;
    const p = RISK_PROFILES[riskKey] || RISK_PROFILES.low;
    const d = buildEcgPath(2400, p.beatWidth, 80, p.amp, p.jitter);
    path.setAttribute("d", d);
  }

  renderHeroEcg();

  /* ============================================================
     Segmented (Yes/No, Sex) controls
     ============================================================ */
  const segmentedGroups = document.querySelectorAll(".segmented");
  segmentedGroups.forEach((group) => {
    const name = group.dataset.name;
    const hiddenInput = document.getElementById(name);
    const buttons = group.querySelectorAll(".seg-btn");
    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        buttons.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        hiddenInput.value = btn.dataset.value;
        hiddenInput.dispatchEvent(new Event("change"));
        updateSubmitHint();
      });
    });
  });

  /* ============================================================
     Submit hint / readiness check
     ============================================================ */
  const form = document.getElementById("predictionForm");
  const submitHint = document.getElementById("submitHint");
  const predictBtn = document.getElementById("predictBtn");

  function fieldElements() {
    return Array.from(form.querySelectorAll("input[required], select[required]"));
  }

  function updateSubmitHint() {
    const fields = fieldElements();
    const filled = fields.filter((f) => f.value !== "").length;
    const total = fields.length;
    if (filled === total) {
      submitHint.textContent = "All set — run the assessment when ready.";
    } else {
      submitHint.textContent = `${filled} of ${total} fields complete.`;
    }
  }

  form.addEventListener("input", updateSubmitHint);
  form.addEventListener("change", updateSubmitHint);
  updateSubmitHint();

  /* ============================================================
     Panel completion + progress stepper
     ============================================================ */
  const panels = Array.from(document.querySelectorAll(".panel[data-panel]"));
  const stepperNodes = Array.from(document.querySelectorAll(".stepper-node"));
  const stepperFill = document.getElementById("stepperFill");

  function panelFields(panel) {
    return Array.from(panel.querySelectorAll("input[required], select[required]"));
  }

  function updatePanelStates() {
    let completedPanels = 0;

    panels.forEach((panel) => {
      const fields = panelFields(panel);
      const filled = fields.filter((f) => f.value !== "").length;
      const isComplete = filled === fields.length;
      panel.classList.toggle("complete", isComplete);

      const status = panel.querySelector("[data-panel-status]");
      if (status) status.textContent = isComplete ? "Complete" : `${filled}/${fields.length}`;

      const node = stepperNodes.find((n) => n.dataset.target === panel.id);
      if (node) node.classList.toggle("complete", isComplete);

      if (isComplete) completedPanels++;
    });

    stepperFill.style.width = `${(completedPanels / panels.length) * 100}%`;
  }

  form.addEventListener("input", updatePanelStates);
  form.addEventListener("change", updatePanelStates);
  updatePanelStates();

  stepperNodes.forEach((node) => {
    node.addEventListener("click", () => {
      const target = document.getElementById(node.dataset.target);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start", inline: "nearest" });
    });
  });

  /* ============================================================
     Result rendering
     ============================================================ */
  const resultBox = document.getElementById("result");
  const errorBox = document.getElementById("errorBox");
  const monitor = resultBox.querySelector(".monitor");
  const probNumber = document.getElementById("probNumber");
  const riskLevelEl = document.getElementById("riskLevel");
  const diagnosisLine = document.getElementById("diagnosisLine");
  const modelUsedEl = document.getElementById("modelUsed");
  const gaugeFill = document.getElementById("gaugeFill");

  const GAUGE_CIRC = 2 * Math.PI * 54; // r=54

  function riskKeyFromLabel(label) {
    const l = label.toLowerCase();
    if (l.includes("high")) return "high";
    if (l.includes("moderate")) return "moderate";
    return "low";
  }

  function animateNumber(el, target, suffix, duration) {
    const start = performance.now();
    const from = 0;
    function tick(now) {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      const value = from + (target - from) * eased;
      el.textContent = value.toFixed(1) + suffix;
      if (t < 1) requestAnimationFrame(tick);
      else el.textContent = target.toFixed(1) + suffix;
    }
    requestAnimationFrame(tick);
  }

  function showResult(data) {
    errorBox.hidden = true;
    const hasProb = data.probability !== null && data.probability !== undefined;
    const riskKey = riskKeyFromLabel(data.risk_level);

    monitor.classList.remove("risk-low", "risk-moderate", "risk-high");
    monitor.classList.add(`risk-${riskKey}`);

    if (hasProb) {
      animateNumber(probNumber, data.probability, "%", 900);
      const offset = GAUGE_CIRC * (1 - data.probability / 100);
      requestAnimationFrame(() => {
        gaugeFill.style.strokeDashoffset = offset;
      });
    } else {
      probNumber.textContent = "—";
      gaugeFill.style.strokeDashoffset = GAUGE_CIRC;
    }

    riskLevelEl.textContent = data.risk_level;
    modelUsedEl.textContent = data.model_used ? data.model_used : "";
    diagnosisLine.textContent =
      data.prediction === 1
        ? "The model flags patterns consistent with heart disease risk in this profile."
        : "The model did not flag significant heart disease risk in this profile.";

    renderResultEcg(riskKey);

    resultBox.hidden = false;
    resultBox.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  function showError(message) {
    resultBox.hidden = true;
    errorBox.hidden = false;
    errorBox.textContent = message;
    errorBox.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  /* ============================================================
     Submit handler
     ============================================================ */
  form.addEventListener("submit", function (e) {
    e.preventDefault();

    const fields = fieldElements();
    const missing = fields.filter((f) => f.value === "");
    if (missing.length) {
      showError("Please complete every field before running the assessment.");
      updateSubmitHint();
      return;
    }

    predictBtn.disabled = true;
    predictBtn.classList.add("loading");
    const originalLabel = predictBtn.querySelector(".btn-label").textContent;
    predictBtn.querySelector(".btn-label").textContent = "Analyzing…";

    const formData = new FormData(form);

    fetch("/predict", { method: "POST", body: formData })
      .then((res) => res.json())
      .then((data) => {
        if (data.success) {
          showResult(data);
        } else {
          showError(data.message || "Something went wrong. Please check your inputs and try again.");
        }
      })
      .catch(() => {
        showError("Couldn't reach the prediction service. Please try again.");
      })
      .finally(() => {
        predictBtn.disabled = false;
        predictBtn.classList.remove("loading");
        predictBtn.querySelector(".btn-label").textContent = originalLabel;
      });
  });
})();