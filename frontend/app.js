/**
 * BankPropensity AI - Frontend Engine
 * Real-time inference client, interactive gauge animator & campaign prioritization.
 */

// Configuration - use relative paths when served over HTTP(S) so ngrok / reverse proxies work seamlessly
let API_BASE = (window.location.origin && window.location.origin.startsWith("http") && !window.location.origin.includes(":3000") && !window.location.origin.includes(":5500"))
  ? ""
  : "http://127.0.0.1:8000";

let optimalThreshold = 0.45695; // 45.70% calibrated cutoff
const ARC_TOTAL_LENGTH = 298.45; // Semi-circle circumference for R=95

// DOM Elements
const apiStatusPill = document.getElementById("apiStatusPill");
const statusText = document.getElementById("statusText");
const thresholdVal = document.getElementById("thresholdVal");
const heroThresholdVal = document.getElementById("heroThresholdVal");
const metaThreshold = document.getElementById("metaThreshold");

// Form & Inputs
const propensityForm = document.getElementById("propensityForm");
const ageInput = document.getElementById("ageInput");
const jobSelect = document.getElementById("jobSelect");
const maritalSelect = document.getElementById("maritalSelect");
const educationSelect = document.getElementById("educationSelect");
const defaultSelect = document.getElementById("defaultSelect");
const housingSelect = document.getElementById("housingSelect");

// Secondary / Economic inputs
const loanSelect = document.getElementById("loanSelect");
const contactSelect = document.getElementById("contactSelect");
const monthSelect = document.getElementById("monthSelect");
const daySelect = document.getElementById("daySelect");
const pdaysInput = document.getElementById("pdaysInput");
const previousInput = document.getElementById("previousInput");
const poutcomeSelect = document.getElementById("poutcomeSelect");
const empVarInput = document.getElementById("empVarInput");
const consPriceInput = document.getElementById("consPriceInput");
const consConfInput = document.getElementById("consConfInput");
const euriborInput = document.getElementById("euriborInput");
const nrEmployedInput = document.getElementById("nrEmployedInput");

// Buttons & Preset Pills
const btnRunPrediction = document.getElementById("btnRunPrediction");
const btnPresetHigh = document.getElementById("btnPresetHigh");
const btnPresetLow = document.getElementById("btnPresetLow");
const btnPresetAvg = document.getElementById("btnPresetAvg");
const drawerToggleBtn = document.getElementById("drawerToggleBtn");
const drawerContent = document.getElementById("drawerContent");
const drawerArrow = document.getElementById("drawerArrow");

// Market & Economic Context Card
const macroToggleBtn = document.getElementById("macroToggleBtn");
const macroToggleText = document.getElementById("macroToggleText");
const macroDrawerContent = document.getElementById("macroDrawerContent");
const macroArrow = document.getElementById("macroArrow");
const macroStatusBadge = document.getElementById("macroStatusBadge");
const btnMacroRecession = document.getElementById("btnMacroRecession");
const btnMacroStable = document.getElementById("btnMacroStable");
const btnMacroBoom = document.getElementById("btnMacroBoom");

// Gauge & Verdict
const gaugeProgressArc = document.getElementById("gaugeProgressArc");
const gaugePercentText = document.getElementById("gaugePercentText");
const gaugeVerdictPill = document.getElementById("gaugeVerdictPill");
const gaugePillText = document.getElementById("gaugePillText");
const gaugePillIcon = document.getElementById("gaugePillIcon");
const verdictAlertCard = document.getElementById("verdictAlertCard");
const alertTitle = document.getElementById("alertTitle");
const alertDesc = document.getElementById("alertDesc");

// Navigation Tabs
const tabSingleBtn = document.getElementById("tabSingleBtn");
const tabBulkBtn = document.getElementById("tabBulkBtn");
const tabDbBtn = document.getElementById("tabDbBtn");
const tabAnalyticsBtn = document.getElementById("tabAnalyticsBtn");
const singleTab = document.getElementById("singleTab");
const bulkTab = document.getElementById("bulkTab");
const dbTab = document.getElementById("dbTab");
const analyticsTab = document.getElementById("analyticsTab");

// Bulk Scoring
const csvDropzone = document.getElementById("csvDropzone");
const bulkFileInput = document.getElementById("bulkFileInput");
const fileChip = document.getElementById("fileChip");
const chipFileName = document.getElementById("chipFileName");
const chipFileSize = document.getElementById("chipFileSize");
const btnRemoveFile = document.getElementById("btnRemoveFile");
const btnScoreAll = document.getElementById("btnScoreAll");

// Settings Modal
const settingsBtn = document.getElementById("settingsBtn");
const settingsModal = document.getElementById("settingsModal");
const modalCloseBtn = document.getElementById("modalCloseBtn");
const apiBaseInput = document.getElementById("apiBaseInput");
const btnSaveSettings = document.getElementById("btnSaveSettings");
const toastStack = document.getElementById("toastStack");

let selectedBulkFile = null;
let currentDisplayedPercent = 0;

// Preset Data Profiles
const PRESETS = {
  high: {
    age: 35,
    job: "technician",
    marital: "married",
    education: "university.degree",
    default: "no",
    housing: "yes",
    loan: "no",
    contact: "cellular",
    month: "mar",
    day_of_week: "thu",
    pdays: 3,
    previous: 2,
    poutcome: "success",
    emp_var_rate: -1.8,
    cons_price_idx: 92.893,
    cons_conf_idx: -46.2,
    euribor3m: 1.299,
    nr_employed: 5099.1,
    targetScore: 78.4
  },
  low: {
    age: 29,
    job: "blue-collar",
    marital: "single",
    education: "basic.6y",
    default: "unknown",
    housing: "no",
    loan: "no",
    contact: "telephone",
    month: "may",
    day_of_week: "mon",
    pdays: 999,
    previous: 0,
    poutcome: "nonexistent",
    emp_var_rate: 1.4,
    cons_price_idx: 94.465,
    cons_conf_idx: -41.8,
    euribor3m: 4.962,
    nr_employed: 5228.1,
    targetScore: 3.6
  },
  average: {
    age: 40,
    job: "admin.",
    marital: "married",
    education: "high.school",
    default: "no",
    housing: "yes",
    loan: "no",
    contact: "cellular",
    month: "may",
    day_of_week: "mon",
    pdays: 999,
    previous: 0,
    poutcome: "nonexistent",
    emp_var_rate: -1.8,
    cons_price_idx: 92.893,
    cons_conf_idx: -46.2,
    euribor3m: 1.299,
    nr_employed: 5099.1,
    targetScore: 18.2
  }
};

const MACRO_PRESETS = {
  recession: {
    label: "Low-Rate / Recession",
    emp_var_rate: -1.8,
    cons_price_idx: 92.893,
    cons_conf_idx: -46.2,
    euribor3m: 1.299,
    nr_employed: 5099.1
  },
  stable: {
    label: "Stable Market",
    emp_var_rate: -0.1,
    cons_price_idx: 93.200,
    cons_conf_idx: -42.0,
    euribor3m: 4.120,
    nr_employed: 5195.8
  },
  boom: {
    label: "High-Rate Boom",
    emp_var_rate: 1.4,
    cons_price_idx: 94.465,
    cons_conf_idx: -41.8,
    euribor3m: 4.962,
    nr_employed: 5228.1
  }
};

/* ==========================================================================
   INITIALIZATION
   ========================================================================== */
document.addEventListener("DOMContentLoaded", () => {
  initHealthCheck();
  initTabs();
  initPresets();
  initMacroContext();
  initSinglePrediction();
  initDrawer();
  initBulkScoring();
  initDatabaseTab();
  initAnalyticsTab();
  initSettingsModal();

  // Initial Page Load (Idle State): 0% arc, --%, Ready to Score, Awaiting Customer Inputs
  renderIdleState();
});

/* ==========================================================================
   1. API HEALTH CHECK
   ========================================================================== */
async function initHealthCheck() {
  try {
    const res = await fetch(`${API_BASE}/health`, { method: "GET" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    if (data.status === "healthy") {
      apiStatusPill.classList.remove("offline");
      statusText.textContent = "API Connected";

      if (data.threshold) {
        optimalThreshold = parseFloat(data.threshold);
        const threshStr = (optimalThreshold * 100).toFixed(2) + "%";
        thresholdVal.textContent = threshStr;
        heroThresholdVal.textContent = threshStr;
        metaThreshold.textContent = `${optimalThreshold.toFixed(5)} (${threshStr})`;
      }
    } else {
      markApiOffline();
    }
  } catch (err) {
    console.warn("FastAPI backend not reachable:", err.message);
    markApiOffline();
  }
}

function markApiOffline() {
  apiStatusPill.classList.add("offline");
  statusText.textContent = "API Offline";
  thresholdVal.textContent = "45.70%";
}

/* ==========================================================================
   2. TABS SWITCHING
   ========================================================================== */
function initTabs() {
  tabSingleBtn.addEventListener("click", () => switchTab("single"));
  tabBulkBtn.addEventListener("click", () => switchTab("bulk"));
  tabDbBtn.addEventListener("click", () => switchTab("db"));
  if (tabAnalyticsBtn) {
    tabAnalyticsBtn.addEventListener("click", () => switchTab("analytics"));
  }
}

function switchTab(target) {
  tabSingleBtn.classList.toggle("active", target === "single");
  tabBulkBtn.classList.toggle("active", target === "bulk");
  tabDbBtn.classList.toggle("active", target === "db");
  if (tabAnalyticsBtn) tabAnalyticsBtn.classList.toggle("active", target === "analytics");

  singleTab.classList.toggle("active", target === "single");
  bulkTab.classList.toggle("active", target === "bulk");
  dbTab.classList.toggle("active", target === "db");
  if (analyticsTab) analyticsTab.classList.toggle("active", target === "analytics");

  if (target === "db") {
    loadDatabaseTab();
  } else if (target === "analytics") {
    loadAnalyticsTab();
  }
}

/* ==========================================================================
   3. SCENARIO PRESETS
   ========================================================================== */
function initPresets() {
  const presetButtons = [btnPresetHigh, btnPresetLow, btnPresetAvg];

  btnPresetHigh.addEventListener("click", () => {
    setActivePreset(btnPresetHigh, presetButtons);
    applyPresetData(PRESETS.high);
    showToast("Loaded 'High Propensity' scenario preset.", "info");
  });

  btnPresetLow.addEventListener("click", () => {
    setActivePreset(btnPresetLow, presetButtons);
    applyPresetData(PRESETS.low);
    showToast("Loaded 'Low Propensity' scenario preset.", "info");
  });

  btnPresetAvg.addEventListener("click", () => {
    setActivePreset(btnPresetAvg, presetButtons);
    applyPresetData(PRESETS.average);
    showToast("Loaded 'Average Lead' scenario preset.", "info");
  });
}

function setActivePreset(activeBtn, allButtons) {
  allButtons.forEach(btn => btn.classList.remove("active"));
  activeBtn.classList.add("active");
}

function applyPresetData(data) {
  // Section 1 Core Demographics
  ageInput.value = data.age;
  jobSelect.value = data.job;
  maritalSelect.value = data.marital;
  educationSelect.value = data.education;
  defaultSelect.value = data.default;
  housingSelect.value = data.housing;

  // Secondary Features
  loanSelect.value = data.loan;
  contactSelect.value = data.contact;
  monthSelect.value = data.month;
  daySelect.value = data.day_of_week;
  pdaysInput.value = data.pdays;
  previousInput.value = data.previous;
  poutcomeSelect.value = data.poutcome;
  empVarInput.value = data.emp_var_rate;
  consPriceInput.value = data.cons_price_idx;
  consConfInput.value = data.cons_conf_idx;
  euriborInput.value = data.euribor3m;
  nrEmployedInput.value = data.nr_employed;
  syncMacroPresetFromInputs();

  // Keep gauge in idle state until user clicks "Run Prediction"
  renderIdleState();
  alertDesc.textContent = 'Preset profile loaded. Click "Run Prediction" to evaluate conversion probability for this customer.';
}

/* ==========================================================================
   4. SINGLE CUSTOMER PREDICTION
   ========================================================================== */
function parseDecimalInput(val) {
  return parseFloat(String(val).trim().replace(",", "."));
}

function initSinglePrediction() {
  propensityForm.addEventListener("submit", async (e) => {
    e.preventDefault();

    if (!propensityForm.checkValidity()) {
      propensityForm.reportValidity();
      return;
    }

    // Assemble payload
    const payload = {
      age: parseInt(ageInput.value, 10),
      job: jobSelect.value,
      marital: maritalSelect.value,
      education: educationSelect.value,
      default: defaultSelect.value,
      housing: housingSelect.value,
      loan: loanSelect.value,
      contact: contactSelect.value,
      month: monthSelect.value,
      day_of_week: daySelect.value,
      pdays: parseInt(pdaysInput.value, 10),
      previous: parseInt(previousInput.value, 10),
      poutcome: poutcomeSelect.value,
      "emp.var.rate": parseDecimalInput(empVarInput.value),
      "cons.price.idx": parseDecimalInput(consPriceInput.value),
      "cons.conf.idx": parseDecimalInput(consConfInput.value),
      euribor3m: parseDecimalInput(euriborInput.value),
      "nr.employed": parseDecimalInput(nrEmployedInput.value)
    };

    setButtonLoading(true);

    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      if (!response.ok) {
        let errMsg = `Prediction failed (${response.status})`;
        try {
          const errData = await response.json();
          if (errData.detail) errMsg = typeof errData.detail === "string" ? errData.detail : JSON.stringify(errData.detail);
        } catch (_) {}
        throw new Error(errMsg);
      }

      const result = await response.json();
      const probPct = parseFloat((result.subscription_probability * 100).toFixed(1));
      const isPositive = result.prioritize_customer;

      renderGauge(probPct, isPositive);
      updateAlertCard(result);
      analyticsNeedsRefresh = true;
      loadDatabaseTab();
      showToast("Prediction generated successfully!", "success");

    } catch (err) {
      console.error(err);
      showToast(`Error: ${err.message}`, "error");
    } finally {
      setButtonLoading(false);
    }
  });
}

function setButtonLoading(isLoading) {
  btnRunPrediction.disabled = isLoading;
  if (isLoading) {
    btnRunPrediction.style.opacity = "0.75";
    btnRunPrediction.querySelector(".btn-main-text").textContent = "Predicting...";
  } else {
    btnRunPrediction.style.opacity = "1";
    btnRunPrediction.querySelector(".btn-main-text").textContent = "Run Prediction";
  }
}

/* ==========================================================================
   GAUGE RENDERING & ANIMATION
   ========================================================================== */
function renderIdleState() {
  currentDisplayedPercent = 0;
  gaugeProgressArc.style.strokeDashoffset = ARC_TOTAL_LENGTH.toFixed(2);
  gaugeProgressArc.classList.remove("low-propensity");
  gaugeProgressArc.setAttribute("stroke", "url(#gaugeGreenGrad)");
  gaugePercentText.textContent = "--%";
  gaugeVerdictPill.className = "gauge-verdict-pill neutral";
  gaugePillText.textContent = "Ready to Score";
  gaugePillIcon.textContent = "";

  verdictAlertCard.className = "verdict-alert-card";
  alertTitle.textContent = "Awaiting Customer Inputs";
  alertDesc.textContent = 'Configure customer features on the left and click "Run Prediction" to evaluate conversion probability.';
}

function renderGauge(targetPercent, isHigh) {
  targetPercent = Math.max(0, Math.min(100, targetPercent));

  // Stroke Dashoffset: total length is 298.45 for R=95 semi-circle
  const offset = ARC_TOTAL_LENGTH * (1 - (targetPercent / 100));
  gaugeProgressArc.style.strokeDashoffset = offset.toFixed(2);

  // Gradient & Styling
  if (isHigh) {
    gaugeProgressArc.setAttribute("stroke", "url(#gaugeGreenGrad)");
    gaugeProgressArc.classList.remove("low-propensity");
    gaugeVerdictPill.className = "gauge-verdict-pill positive";
    gaugePillText.textContent = "High Propensity";
    gaugePillIcon.textContent = "✓";
  } else {
    gaugeProgressArc.setAttribute("stroke", "url(#gaugeAmberGrad)");
    gaugeProgressArc.classList.add("low-propensity");
    gaugeVerdictPill.className = "gauge-verdict-pill negative";
    gaugePillText.textContent = "Low Propensity";
    gaugePillIcon.textContent = "";
  }

  // Animate counter text
  const startVal = typeof currentDisplayedPercent === "number" ? currentDisplayedPercent : 0;
  animateCounter(gaugePercentText, startVal, targetPercent, 600);
  currentDisplayedPercent = targetPercent;
}

function updateAlertCard(result) {
  const isHigh = result.prioritize_customer;
  const threshPercent = ((result.threshold || optimalThreshold) * 100).toFixed(2);
  const probPercent = (result.subscription_probability * 100).toFixed(1);

  if (isHigh) {
    verdictAlertCard.className = "verdict-alert-card positive-mode";
    alertTitle.textContent = `Prioritize Outreach — Exceeds ${threshPercent}% optimal threshold`;
    alertDesc.textContent = `Customer shows a high predicted subscription propensity of ${probPercent}%. Recommend expedited live telemarketing outreach with promotional term deposit terms.`;
  } else {
    verdictAlertCard.className = "verdict-alert-card negative-mode";
    alertTitle.textContent = `Low Conversion Likelihood — Below ${threshPercent}% threshold`;
    alertDesc.textContent = `Predicted conversion probability of ${probPercent}% is below the operational cutoff. Telemarketing call cost exceeds conversion yield; route to automated digital nurturing.`;
  }
}

function animateCounter(element, start, end, duration) {
  const startTime = performance.now();
  const update = (now) => {
    const elapsed = now - startTime;
    const progress = Math.min(elapsed / duration, 1);
    const easeProgress = 1 - Math.pow(1 - progress, 3); // Cubic ease out
    const current = (start + (end - start) * easeProgress).toFixed(1);
    element.textContent = `${current}%`;
    if (progress < 1) {
      requestAnimationFrame(update);
    }
  };
  requestAnimationFrame(update);
}

/* ==========================================================================
   5. ADVANCED COLLAPSIBLE DRAWERS (CAMPAIGN DETAILS & MACRO CONTEXT)
   ========================================================================== */
function initDrawer() {
  drawerToggleBtn.addEventListener("click", () => {
    const isHidden = drawerContent.classList.contains("hidden");
    if (isHidden) {
      drawerContent.classList.remove("hidden");
      drawerArrow.textContent = "▴";
    } else {
      drawerContent.classList.add("hidden");
      drawerArrow.textContent = "▾";
    }
  });
}

function initMacroContext() {
  const macroButtons = [btnMacroRecession, btnMacroStable, btnMacroBoom];
  const macroInputs = [empVarInput, consPriceInput, consConfInput, euriborInput, nrEmployedInput];

  macroToggleBtn.addEventListener("click", () => {
    const isHidden = macroDrawerContent.classList.contains("hidden");
    if (isHidden) {
      macroDrawerContent.classList.remove("hidden");
      macroToggleText.textContent = "Hide Values";
      macroArrow.textContent = "▴";
      macroToggleBtn.setAttribute("aria-expanded", "true");
    } else {
      macroDrawerContent.classList.add("hidden");
      macroToggleText.textContent = "Edit Values";
      macroArrow.textContent = "▾";
      macroToggleBtn.setAttribute("aria-expanded", "false");
    }
  });

  macroButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.macro;
      const preset = MACRO_PRESETS[key];
      if (!preset) return;

      empVarInput.value = preset.emp_var_rate;
      consPriceInput.value = preset.cons_price_idx;
      consConfInput.value = preset.cons_conf_idx;
      euriborInput.value = preset.euribor3m;
      nrEmployedInput.value = preset.nr_employed;

      setActivePreset(btn, macroButtons);
      macroStatusBadge.textContent = preset.label;
      showToast(`Applied '${preset.label}' economic defaults.`, "info");
    });
  });

  macroInputs.forEach((input) => {
    input.addEventListener("input", () => {
      syncMacroPresetFromInputs();
    });
  });

  syncMacroPresetFromInputs();
}

function syncMacroPresetFromInputs() {
  const macroButtons = {
    recession: btnMacroRecession,
    stable: btnMacroStable,
    boom: btnMacroBoom
  };
  const allBtns = Object.values(macroButtons);
  const current = {
    emp_var_rate: parseDecimalInput(empVarInput.value),
    cons_price_idx: parseDecimalInput(consPriceInput.value),
    cons_conf_idx: parseDecimalInput(consConfInput.value),
    euribor3m: parseDecimalInput(euriborInput.value),
    nr_employed: parseDecimalInput(nrEmployedInput.value)
  };

  let matchedKey = null;
  for (const [key, preset] of Object.entries(MACRO_PRESETS)) {
    if (
      Math.abs(current.emp_var_rate - preset.emp_var_rate) < 1e-6 &&
      Math.abs(current.cons_price_idx - preset.cons_price_idx) < 1e-6 &&
      Math.abs(current.cons_conf_idx - preset.cons_conf_idx) < 1e-6 &&
      Math.abs(current.euribor3m - preset.euribor3m) < 1e-6 &&
      Math.abs(current.nr_employed - preset.nr_employed) < 1e-6
    ) {
      matchedKey = key;
      break;
    }
  }

  allBtns.forEach((b) => b.classList.remove("active"));
  if (matchedKey) {
    macroButtons[matchedKey].classList.add("active");
    macroStatusBadge.textContent = MACRO_PRESETS[matchedKey].label;
  } else {
    macroStatusBadge.textContent = "Custom";
  }
}

/* ==========================================================================
   6. BULK SCORING & PRIORITIZATION
   ========================================================================== */

// State for bulk results
let bulkResultsData = [];      // raw results from API (priority-sorted)
let currentSortMode = "priority";   // "priority" | "insertion"
let currentFilterMode = "all";       // "all" | "priority"

function initBulkScoring() {
  csvDropzone.addEventListener("click", () => bulkFileInput.click());

  csvDropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    csvDropzone.classList.add("dragover");
  });

  csvDropzone.addEventListener("dragleave", () => {
    csvDropzone.classList.remove("dragover");
  });

  csvDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    csvDropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length) {
      handleBulkFile(e.dataTransfer.files[0]);
    }
  });

  bulkFileInput.addEventListener("change", (e) => {
    if (e.target.files.length) {
      handleBulkFile(e.target.files[0]);
    }
  });

  btnRemoveFile.addEventListener("click", (e) => {
    e.stopPropagation();
    clearBulkFile();
  });

  // Score All Records → JSON → render table
  btnScoreAll.addEventListener("click", async () => {
    if (!selectedBulkFile) {
      showToast("Please select a CSV file first.", "error");
      return;
    }

    btnScoreAll.disabled = true;
    btnScoreAll.textContent = "Scoring…";
    showToast("Scoring all customer records…", "info");

    try {
      const formData = new FormData();
      formData.append("file", selectedBulkFile);

      const res = await fetch(`${API_BASE}/predict/bulk`, {
        method: "POST",
        body: formData
      });

      if (!res.ok) {
        let err = `Bulk scoring failed (${res.status})`;
        try {
          const j = await res.json();
          if (j.detail) err = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
        } catch (_) {}
        throw new Error(err);
      }

      const data = await res.json();
      bulkResultsData = data.results || [];
      currentSortMode = "priority";
      currentFilterMode = "all";

      // Populate KPI strip
      document.getElementById("kpiTotal").textContent = (data.summary.total_scored || 0).toLocaleString();
      document.getElementById("kpiHighProp").textContent = (data.summary.high_propensity_count || 0).toLocaleString();
      document.getElementById("kpiConvRate").textContent =
        data.summary.total_scored > 0
          ? ((data.summary.high_propensity_count / data.summary.total_scored) * 100).toFixed(1) + "%"
          : "0%";
      document.getElementById("kpiAvgProp").textContent = (data.summary.avg_propensity_pct || 0).toFixed(1) + "%";

      // Show results panel and render table
      document.getElementById("bulkResultsPanel").classList.remove("hidden");

      // Reset sort/filter pill states
      document.getElementById("sortPriorityBtn").classList.add("active");
      document.getElementById("sortInsertionBtn").classList.remove("active");
      document.getElementById("filterAllBtn").classList.add("active");
      document.getElementById("filterPriorityOnlyBtn").classList.remove("active");

      renderResultsTable();
      analyticsNeedsRefresh = true;
      loadDatabaseTab();

      showToast(`Scored ${data.summary.total_scored} leads successfully!`, "success");

    } catch (err) {
      console.error(err);
      showToast(`Error: ${err.message}`, "error");
    } finally {
      btnScoreAll.disabled = false;
      btnScoreAll.innerHTML = "<span>Score &amp; Analyze All Leads</span>";
    }
  });

  // Sort pill buttons
  document.getElementById("sortPriorityBtn").addEventListener("click", () => {
    currentSortMode = "priority";
    document.getElementById("sortPriorityBtn").classList.add("active");
    document.getElementById("sortInsertionBtn").classList.remove("active");
    renderResultsTable();
  });

  document.getElementById("sortInsertionBtn").addEventListener("click", () => {
    currentSortMode = "insertion";
    document.getElementById("sortInsertionBtn").classList.add("active");
    document.getElementById("sortPriorityBtn").classList.remove("active");
    renderResultsTable();
  });

  // Filter pill buttons
  document.getElementById("filterAllBtn").addEventListener("click", () => {
    currentFilterMode = "all";
    document.getElementById("filterAllBtn").classList.add("active");
    document.getElementById("filterPriorityOnlyBtn").classList.remove("active");
    renderResultsTable();
  });

  document.getElementById("filterPriorityOnlyBtn").addEventListener("click", () => {
    currentFilterMode = "priority";
    document.getElementById("filterPriorityOnlyBtn").classList.add("active");
    document.getElementById("filterAllBtn").classList.remove("active");
    renderResultsTable();
  });

  // Download Results CSV button
  document.getElementById("btnDownloadResults").addEventListener("click", () => {
    downloadResultsCSV();
  });
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderResultsTable() {
  let rows = [...bulkResultsData];

  // Apply filter
  if (currentFilterMode === "priority") {
    rows = rows.filter(r => r.verdict === "Prioritize Call");
  }

  // Apply sort
  if (currentSortMode === "priority") {
    rows.sort((a, b) => a.priority_rank - b.priority_rank);
  } else {
    rows.sort((a, b) => a.insertion_order - b.insertion_order);
  }

  const tbody = document.getElementById("resultsTableBody");
  tbody.innerHTML = "";

  const totalRows = rows.length;
  document.getElementById("resultsCountLabel").textContent =
    `Showing ${totalRows.toLocaleString()} lead${totalRows !== 1 ? "s" : ""}`;

  rows.forEach((row) => {
    const isHigh = row.verdict === "Prioritize Call";
    const prob = parseFloat(row.probability) || 0;
    const totalLeads = bulkResultsData.length;

    // Rank badge colour tier
    let rankClass = "rank-low";
    if (row.priority_rank <= Math.ceil(totalLeads * 0.1)) rankClass = "rank-top";
    else if (row.priority_rank <= Math.ceil(totalLeads * 0.4)) rankClass = "rank-mid";

    const jobDisplay = escapeHtml(row.job || "—");
    const eduDisplay = escapeHtml((row.education || "—").replace(/\./g, " "));

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${row.insertion_order}</td>
      <td><span class="rank-badge ${rankClass}">#${row.priority_rank}</span></td>
      <td>${row.age != null ? row.age : "—"}</td>
      <td style="text-transform:capitalize">${jobDisplay}</td>
      <td style="text-transform:capitalize">${eduDisplay}</td>
      <td>${row.duration != null ? row.duration.toLocaleString() : "—"}</td>
      <td>
        <div class="score-cell">
          <div class="score-bar-track">
            <div class="score-bar-fill ${isHigh ? "fill-high" : "fill-low"}" style="width:${Math.min(prob, 100)}%"></div>
          </div>
          <span class="score-pct-text">${prob.toFixed(2)}%</span>
        </div>
      </td>
      <td>
        <span class="status-pill-cell ${isHigh ? "pill-prioritize" : "pill-standard"}">
          ${isHigh ? "Prioritize Call ✓" : "Standard Follow-Up"}
        </span>
      </td>
    `;
    tbody.appendChild(tr);
  });
}

function downloadResultsCSV() {
  let rows = [...bulkResultsData];

  if (currentFilterMode === "priority") {
    rows = rows.filter(r => r.verdict === "Prioritize Call");
  }
  if (currentSortMode === "priority") {
    rows.sort((a, b) => a.priority_rank - b.priority_rank);
  } else {
    rows.sort((a, b) => a.insertion_order - b.insertion_order);
  }

  const headers = [
    "insertion_order", "priority_rank", "age", "job", "marital",
    "education", "housing", "loan", "duration", "campaign",
    "poutcome", "probability", "predicted_subscription", "verdict"
  ];

  const csvLines = [
    "\uFEFF" + headers.join(","),
    ...rows.map(r =>
      headers.map(h => {
        const val = r[h] != null ? r[h] : "";
        const s = String(val);
        return s.includes(",") || s.includes('"') || s.includes("\n")
          ? `"${s.replace(/"/g, '""')}"` : s;
      }).join(",")
    )
  ];

  const blob = new Blob([csvLines.join("\r\n")], { type: "text/csv;charset=utf-8;" });
  downloadBlob(blob, "campaign_scored_results.csv");
  showToast(`Exported ${rows.length} records to CSV.`, "success");
}

function handleBulkFile(file) {
  if (!file.name.toLowerCase().endsWith(".csv")) {
    showToast("Please upload a valid .csv file.", "error");
    return;
  }
  selectedBulkFile = file;
  chipFileName.textContent = file.name;
  chipFileSize.textContent = formatBytes(file.size);
  fileChip.classList.remove("hidden");
  // Reset and hide old results
  document.getElementById("bulkResultsPanel").classList.add("hidden");
  bulkResultsData = [];
  showToast(`File selected: ${file.name}`, "info");
}

function clearBulkFile() {
  selectedBulkFile = null;
  bulkFileInput.value = "";
  fileChip.classList.add("hidden");
  document.getElementById("bulkResultsPanel").classList.add("hidden");
  bulkResultsData = [];
}

function downloadBlob(blob, filename) {
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.style.display = "none";
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  window.URL.revokeObjectURL(url);
  a.remove();
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const k = 1024;
  const sizes = ["B", "KB", "MB", "GB"];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + " " + sizes[i];
}

/* ==========================================================================
   6B. SAVED RECORDS (MYSQL DATABASE TAB)
   ========================================================================== */
const dbState = {
  page: 1,
  pageSize: 20,
  source: "",
  prioritize: ""
};

function initDatabaseTab() {
  const btnRefreshDb = document.getElementById("btnRefreshDb");
  const dbPrevBtn = document.getElementById("dbPrevBtn");
  const dbNextBtn = document.getElementById("dbNextBtn");
  const srcPills = document.querySelectorAll(".db-src-pill");
  const prioPills = document.querySelectorAll(".db-prio-pill");

  btnRefreshDb.addEventListener("click", () => loadDatabaseTab());

  srcPills.forEach((pill) => {
    pill.addEventListener("click", () => {
      srcPills.forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      dbState.source = pill.dataset.source || "";
      dbState.page = 1;
      loadDatabaseTab();
    });
  });

  prioPills.forEach((pill) => {
    pill.addEventListener("click", () => {
      prioPills.forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      dbState.prioritize = pill.dataset.prio || "";
      dbState.page = 1;
      loadDatabaseTab();
    });
  });

  dbPrevBtn.addEventListener("click", () => {
    if (dbState.page > 1) {
      dbState.page -= 1;
      loadDatabaseTab();
    }
  });

  dbNextBtn.addEventListener("click", () => {
    dbState.page += 1;
    loadDatabaseTab();
  });
}

async function loadDatabaseTab() {
  const connBadge = document.getElementById("dbConnBadge");
  const offlineBanner = document.getElementById("dbOfflineBanner");
  const tbody = document.getElementById("dbTableBody");
  const pageInfo = document.getElementById("dbPageInfo");
  const pageNum = document.getElementById("dbPageNum");
  const prevBtn = document.getElementById("dbPrevBtn");
  const nextBtn = document.getElementById("dbNextBtn");

  try {
    const params = new URLSearchParams({
      page: String(dbState.page),
      page_size: String(dbState.pageSize)
    });
    if (dbState.source) params.set("source", dbState.source);
    if (dbState.prioritize) params.set("prioritize_customer", dbState.prioritize);

    const [statsRes, listRes] = await Promise.all([
      fetch(`${API_BASE}/db/stats`),
      fetch(`${API_BASE}/customers?${params.toString()}`)
    ]);

    const stats = await statsRes.json();
    const listData = await listRes.json();

    const isConnected = Boolean(stats.db_connected && listData.db_connected);
    connBadge.textContent = isConnected ? "MySQL Connected" : "MySQL Offline";
    connBadge.classList.toggle("online", isConnected);
    connBadge.classList.toggle("offline", !isConnected);
    offlineBanner.classList.toggle("hidden", isConnected);

    const bySource = stats.by_source || {};
    const singleCnt = bySource.single_ui || 0;
    const bulkCnt = bySource.bulk_upload || 0;
    const seedCnt = bySource.csv_seed || 0;

    document.getElementById("dbTotalCustomers").textContent = (stats.total_customers || 0).toLocaleString();
    document.getElementById("dbHighPropCount").textContent = (stats.high_propensity_count || 0).toLocaleString();
    document.getElementById("dbUiBulkCount").textContent = (singleCnt + bulkCnt).toLocaleString();
    document.getElementById("dbUiBulkSub").textContent = `Single: ${singleCnt.toLocaleString()} • Bulk: ${bulkCnt.toLocaleString()}`;
    document.getElementById("dbSeedCount").textContent = seedCnt.toLocaleString();

    const items = listData.items || [];
    tbody.innerHTML = "";

    if (!items.length) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td colspan="10" style="text-align:center;color:#716B64;padding:1.5rem;">${
        isConnected ? "No records match the current filters." : "Database unavailable."
      }</td>`;
      tbody.appendChild(tr);
    } else {
      items.forEach((row) => {
        const probPct = row.subscription_probability != null ? row.subscription_probability * 100 : 0;
        const isHigh = Boolean(row.prioritize_customer);
        const createdText = row.created_at ? new Date(row.created_at).toLocaleString() : "—";
        const actualText = row.actual_subscribed ? escapeHtml(row.actual_subscribed) : "—";
        const srcClass = `source-${escapeHtml(row.source || "csv_seed")}`;

        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>#${row.id}</td>
          <td><span class="source-badge ${srcClass}">${escapeHtml(row.source || "—")}</span></td>
          <td>${row.age != null ? row.age : "—"}</td>
          <td style="text-transform:capitalize">${escapeHtml(row.job || "—")}</td>
          <td style="text-transform:capitalize">${escapeHtml((row.education || "—").replace(/\./g, " "))}</td>
          <td style="text-transform:capitalize">${escapeHtml(row.poutcome || "—")}</td>
          <td>
            <div class="score-cell">
              <div class="score-bar-track">
                <div class="score-bar-fill ${isHigh ? "fill-high" : "fill-low"}" style="width:${Math.min(probPct, 100)}%"></div>
              </div>
              <span class="score-pct-text">${probPct.toFixed(2)}%</span>
            </div>
          </td>
          <td>
            <span class="status-pill-cell ${isHigh ? "pill-prioritize" : "pill-standard"}">
              ${isHigh ? "Prioritize Call ✓" : "Standard Follow-Up"}
            </span>
          </td>
          <td style="text-transform:uppercase">${actualText}</td>
          <td style="color:#716B64;font-size:0.75rem">${escapeHtml(createdText)}</td>
        `;
        tbody.appendChild(tr);
      });
    }

    const total = listData.total || 0;
    const totalPages = Math.max(listData.total_pages || 1, 1);
    const startIdx = total === 0 ? 0 : (listData.page - 1) * listData.page_size + 1;
    const endIdx = Math.min(listData.page * listData.page_size, total);

    pageInfo.textContent = `Showing ${startIdx.toLocaleString()}–${endIdx.toLocaleString()} of ${total.toLocaleString()} records`;
    pageNum.textContent = `Page ${listData.page} of ${totalPages}`;
    prevBtn.disabled = listData.page <= 1;
    nextBtn.disabled = listData.page >= totalPages;
  } catch (err) {
    console.warn("Failed to load DB records:", err);
    connBadge.textContent = "MySQL Error";
    connBadge.classList.remove("online");
    connBadge.classList.add("offline");
    offlineBanner.classList.remove("hidden");
  }
}

/* ==========================================================================
   6C. CAMPAIGN ANALYTICS TAB (CHART.JS + GET /api/analytics)
   ========================================================================== */
let analyticsLoadedOnce = false;
let analyticsNeedsRefresh = true;
let cachedAnalyticsData = null;
let monthlyChartInst = null;
let poutcomeChartInst = null;
let scoreDistChartInst = null;

const analyticsChartTypes = {
  monthly: "combo",
  poutcome: "doughnut",
  scoreDist: "bar",
};

const ANALYTICS_TOOLTIP_STYLE = {
  backgroundColor: "#2C2A29",
  titleColor: "#FAF8F5",
  bodyColor: "#F2EFEB",
  borderColor: "#674832",
  borderWidth: 1,
  padding: 10,
  cornerRadius: 8,
};

function initAnalyticsTab() {
  const refreshBtn = document.getElementById("btnRefreshAnalytics");
  if (refreshBtn) {
    refreshBtn.addEventListener("click", () => loadAnalyticsTab({ force: true }));
  }

  analyticsTab.addEventListener("click", (e) => {
    const btn = e.target.closest(".chart-toggle-btn");
    if (!btn) return;
    const chartKey = btn.dataset.chart;
    const nextType = btn.dataset.type;
    if (!chartKey || !nextType || analyticsChartTypes[chartKey] === nextType) return;

    analyticsChartTypes[chartKey] = nextType;
    const group = btn.closest(".chart-type-toggle");
    if (group) {
      group.querySelectorAll(".chart-toggle-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
    }

    if (!cachedAnalyticsData) return;
    if (chartKey === "monthly") renderMonthlyChart(cachedAnalyticsData);
    else if (chartKey === "poutcome") renderPoutcomeChart(cachedAnalyticsData);
    else if (chartKey === "scoreDist") renderScoreDistChart(cachedAnalyticsData);
  });
}

async function loadAnalyticsTab({ force = false } = {}) {
  if (!analyticsTab) return;
  if (analyticsLoadedOnce && !analyticsNeedsRefresh && !force) return;

  const badge = document.getElementById("analyticsRecordBadge");
  const offlineBanner = document.getElementById("analyticsOfflineBanner");
  badge.textContent = "Loading Analytics…";

  try {
    const res = await fetch(`${API_BASE}/api/analytics`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    if (!data.db_connected) {
      throw new Error(data.error || "MySQL offline");
    }

    cachedAnalyticsData = data;
    analyticsLoadedOnce = true;
    analyticsNeedsRefresh = false;

    badge.textContent = `${(data.total_records || 0).toLocaleString()} MySQL Records`;
    badge.classList.add("online");
    badge.classList.remove("offline");
    offlineBanner.classList.add("hidden");

    const threshPct = ((data.threshold || optimalThreshold) * 100).toFixed(2);
    document.getElementById("analyticsThresholdChip").textContent = `Cutoff: ${threshPct}%`;

    renderAnalyticsCharts(cachedAnalyticsData);
  } catch (err) {
    console.warn("Failed to load Campaign Analytics:", err);
    badge.textContent = "Analytics Offline";
    badge.classList.remove("online");
    badge.classList.add("offline");
    offlineBanner.classList.remove("hidden");
  }
}

function renderAnalyticsCharts(data) {
  if (typeof window.Chart !== "function" || !data) return;
  renderMonthlyChart(data);
  renderPoutcomeChart(data);
  renderScoreDistChart(data);
}

function renderMonthlyChart(data) {
  if (typeof window.Chart !== "function") return;
  const byMonth = Array.isArray(data.by_month) ? data.by_month : [];
  const bestMonth = byMonth.reduce(
    (best, cur) => (cur.prioritize_rate_pct > (best?.prioritize_rate_pct ?? -1) ? cur : best),
    null
  );
  if (bestMonth) {
    document.getElementById("analyticsBestMonthChip").textContent =
      `Peak Rate: ${bestMonth.label} (${bestMonth.prioritize_rate_pct.toFixed(1)}%)`;
  }

  const mode = analyticsChartTypes.monthly || "combo";
  const canvas = document.getElementById("analyticsMonthlyChart");
  if (monthlyChartInst) {
    monthlyChartInst.destroy();
    monthlyChartInst = null;
  }

  let datasets;
  if (mode === "line") {
    datasets = [
      {
        type: "line",
        label: "Total Calls / Contacts",
        data: byMonth.map((m) => m.total_contacts),
        borderColor: "#B99A70",
        backgroundColor: "rgba(185, 154, 112, 0.2)",
        pointBackgroundColor: "#B99A70",
        pointBorderColor: "#FAF8F5",
        pointBorderWidth: 1.5,
        pointRadius: 4,
        borderWidth: 2,
        tension: 0.3,
        fill: true,
        yAxisID: "yVolume",
      },
      {
        type: "line",
        label: "Prioritization Rate (%)",
        data: byMonth.map((m) => m.prioritize_rate_pct),
        borderColor: "#B85D3B",
        backgroundColor: "rgba(184, 93, 59, 0.14)",
        pointBackgroundColor: "#B85D3B",
        pointBorderColor: "#FAF8F5",
        pointBorderWidth: 2,
        pointRadius: 4.5,
        borderWidth: 2.5,
        tension: 0.3,
        yAxisID: "yRate",
      },
      {
        type: "line",
        label: "Historical Conversion Rate (%)",
        data: byMonth.map((m) => m.conversion_rate_pct),
        borderColor: "#2C2A29",
        borderDash: [5, 4],
        pointBackgroundColor: "#2C2A29",
        pointRadius: 3.5,
        borderWidth: 2,
        tension: 0.3,
        yAxisID: "yRate",
      },
    ];
  } else if (mode === "bar") {
    datasets = [
      {
        type: "bar",
        label: "Total Calls / Contacts",
        data: byMonth.map((m) => m.total_contacts),
        backgroundColor: "rgba(185, 154, 112, 0.65)",
        borderColor: "#B99A70",
        borderWidth: 1,
        borderRadius: 5,
        yAxisID: "yVolume",
      },
      {
        type: "bar",
        label: "Prioritization Rate (%)",
        data: byMonth.map((m) => m.prioritize_rate_pct),
        backgroundColor: "#B85D3B",
        borderRadius: 5,
        yAxisID: "yRate",
      },
      {
        type: "bar",
        label: "Historical Conversion Rate (%)",
        data: byMonth.map((m) => m.conversion_rate_pct),
        backgroundColor: "#2C2A29",
        borderRadius: 5,
        yAxisID: "yRate",
      },
    ];
  } else {
    datasets = [
      {
        type: "bar",
        label: "Total Calls / Contacts",
        data: byMonth.map((m) => m.total_contacts),
        backgroundColor: "rgba(185, 154, 112, 0.55)",
        borderColor: "#B99A70",
        borderWidth: 1,
        borderRadius: 6,
        yAxisID: "yVolume",
        order: 2,
      },
      {
        type: "line",
        label: "Prioritization Rate (%)",
        data: byMonth.map((m) => m.prioritize_rate_pct),
        borderColor: "#B85D3B",
        backgroundColor: "rgba(184, 93, 59, 0.14)",
        pointBackgroundColor: "#B85D3B",
        pointBorderColor: "#FAF8F5",
        pointBorderWidth: 2,
        pointRadius: 4.5,
        borderWidth: 2.5,
        tension: 0.25,
        yAxisID: "yRate",
        order: 1,
      },
      {
        type: "line",
        label: "Historical Conversion Rate (%)",
        data: byMonth.map((m) => m.conversion_rate_pct),
        borderColor: "#2C2A29",
        borderDash: [5, 4],
        pointBackgroundColor: "#2C2A29",
        pointRadius: 3.5,
        borderWidth: 2,
        tension: 0.25,
        yAxisID: "yRate",
        order: 0,
      },
    ];
  }

  monthlyChartInst = new window.Chart(canvas.getContext("2d"), {
    data: {
      labels: byMonth.map((m) => m.label),
      datasets,
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          labels: { color: "#2C2A29", font: { family: "Plus Jakarta Sans", size: 11, weight: "600" }, boxWidth: 12 },
        },
        tooltip: {
          ...ANALYTICS_TOOLTIP_STYLE,
          callbacks: {
            label: (ctx) => {
              if (ctx.datasetIndex === 0) return `Total Contacts: ${Number(ctx.parsed.y).toLocaleString()}`;
              return `${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(2)}%`;
            },
          },
        },
      },
      scales: {
        x: {
          ticks: { color: "#2C2A29", font: { family: "Plus Jakarta Sans", size: 11, weight: "600" } },
          grid: { display: false },
        },
        yVolume: {
          type: "linear",
          position: "left",
          beginAtZero: true,
          title: { display: true, text: "Call Volume", color: "#716B64", font: { size: 11, weight: "600" } },
          ticks: { color: "#716B64", font: { family: "JetBrains Mono", size: 10 } },
          grid: { color: "#DCD5CD" },
        },
        yRate: {
          type: "linear",
          position: "right",
          beginAtZero: true,
          max: 100,
          title: { display: true, text: "Rate (%)", color: "#B85D3B", font: { size: 11, weight: "600" } },
          ticks: {
            color: "#B85D3B",
            font: { family: "JetBrains Mono", size: 10 },
            callback: (v) => `${v}%`,
          },
          grid: { drawOnChartArea: false },
        },
      },
    },
  });
}

function renderPoutcomeChart(data) {
  if (typeof window.Chart !== "function") return;
  const byPout = Array.isArray(data.by_poutcome) ? data.by_poutcome : [];
  const mode = analyticsChartTypes.poutcome || "doughnut";
  const canvas = document.getElementById("analyticsPoutcomeChart");
  if (poutcomeChartInst) {
    poutcomeChartInst.destroy();
    poutcomeChartInst = null;
  }

  const warmColors = ["#B85D3B", "#674832", "#B99A70"];
  const warmRadialColors = ["rgba(184, 93, 59, 0.86)", "rgba(103, 72, 50, 0.82)", "rgba(185, 154, 112, 0.82)"];

  if (mode === "bar") {
    poutcomeChartInst = new window.Chart(canvas.getContext("2d"), {
      type: "bar",
      data: {
        labels: byPout.map((p) => p.label),
        datasets: [
          {
            label: "Prioritization Rate (%)",
            data: byPout.map((p) => p.prioritize_rate_pct),
            backgroundColor: warmColors,
            borderRadius: 6,
          },
          {
            label: "Historical Conversion Rate (%)",
            data: byPout.map((p) => p.conversion_rate_pct),
            backgroundColor: ["rgba(44, 42, 41, 0.85)", "rgba(44, 42, 41, 0.55)", "rgba(44, 42, 41, 0.35)"],
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            labels: { color: "#2C2A29", font: { family: "Plus Jakarta Sans", size: 11, weight: "600" }, boxWidth: 12 },
          },
          tooltip: {
            ...ANALYTICS_TOOLTIP_STYLE,
            callbacks: {
              afterBody: (items) => {
                const idx = items[0]?.dataIndex;
                const seg = idx != null ? byPout[idx] : null;
                return seg ? `Segment Volume: ${seg.count.toLocaleString()} contacts` : "";
              },
              label: (ctx) => `${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(2)}%`,
            },
          },
        },
        scales: {
          x: {
            ticks: { color: "#2C2A29", font: { family: "Plus Jakarta Sans", size: 11, weight: "600" } },
            grid: { display: false },
          },
          y: {
            beginAtZero: true,
            max: 100,
            ticks: {
              color: "#716B64",
              font: { family: "JetBrains Mono", size: 10 },
              callback: (v) => `${v}%`,
            },
            grid: { color: "#DCD5CD" },
          },
        },
      },
    });
    return;
  }

  const isPolar = mode === "polarArea";
  poutcomeChartInst = new window.Chart(canvas.getContext("2d"), {
    type: isPolar ? "polarArea" : "doughnut",
    data: {
      labels: byPout.map((p) => p.label),
      datasets: [
        {
          label: "Prioritization Rate (%)",
          data: byPout.map((p) => p.prioritize_rate_pct),
          backgroundColor: isPolar ? warmRadialColors : warmColors,
          borderColor: "#FAF8F5",
          borderWidth: 2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: isPolar ? undefined : "58%",
      scales: isPolar
        ? {
            r: {
              beginAtZero: true,
              max: 100,
              ticks: {
                color: "#716B64",
                backdropColor: "transparent",
                font: { family: "JetBrains Mono", size: 10 },
                callback: (v) => `${v}%`,
              },
              grid: { color: "#DCD5CD" },
              angleLines: { color: "#DCD5CD" },
            },
          }
        : undefined,
      plugins: {
        legend: {
          position: "bottom",
          labels: { color: "#2C2A29", font: { family: "Plus Jakarta Sans", size: 11, weight: "600" }, boxWidth: 12, padding: 14 },
        },
        tooltip: {
          ...ANALYTICS_TOOLTIP_STYLE,
          callbacks: {
            label: (ctx) => {
              const seg = byPout[ctx.dataIndex];
              if (!seg) return "";
              return [
                `Prioritization Rate: ${seg.prioritize_rate_pct.toFixed(2)}%`,
                `Historical Conversion: ${seg.conversion_rate_pct.toFixed(2)}%`,
                `Segment Volume: ${seg.count.toLocaleString()} contacts`,
              ];
            },
          },
        },
      },
    },
  });
}

function renderScoreDistChart(data) {
  if (typeof window.Chart !== "function") return;
  const buckets = Array.isArray(data.probability_buckets) ? data.probability_buckets : [];
  const mode = analyticsChartTypes.scoreDist || "bar";
  const canvas = document.getElementById("analyticsScoreDistChart");
  if (scoreDistChartInst) {
    scoreDistChartInst.destroy();
    scoreDistChartInst = null;
  }

  const isLineOrArea = mode === "line" || mode === "area";
  const isArea = mode === "area";

  const datasets = isLineOrArea
    ? [
        {
          label: "Standard Follow-Up (< Cutoff)",
          data: buckets.map((b) => b.below_threshold_count),
          borderColor: "#674832",
          backgroundColor: isArea ? "rgba(185, 154, 112, 0.35)" : "transparent",
          pointBackgroundColor: "#674832",
          pointBorderColor: "#FAF8F5",
          pointBorderWidth: 1.5,
          pointRadius: 4,
          borderWidth: 2.2,
          tension: 0.32,
          fill: isArea,
        },
        {
          label: "Prioritize Call (>= Cutoff)",
          data: buckets.map((b) => b.above_threshold_count),
          borderColor: "#B85D3B",
          backgroundColor: isArea ? "rgba(184, 93, 59, 0.28)" : "transparent",
          pointBackgroundColor: "#B85D3B",
          pointBorderColor: "#FAF8F5",
          pointBorderWidth: 1.5,
          pointRadius: 4,
          borderWidth: 2.5,
          tension: 0.32,
          fill: isArea,
        },
      ]
    : [
        {
          label: "Standard Follow-Up (< Cutoff)",
          data: buckets.map((b) => b.below_threshold_count),
          backgroundColor: "#C9C2BA",
          borderColor: "#B99A70",
          borderWidth: 1,
          borderRadius: 4,
        },
        {
          label: "Prioritize Call (>= Cutoff)",
          data: buckets.map((b) => b.above_threshold_count),
          backgroundColor: "#B85D3B",
          borderColor: "#A65330",
          borderWidth: 1,
          borderRadius: 4,
        },
      ];

  scoreDistChartInst = new window.Chart(canvas.getContext("2d"), {
    type: isLineOrArea ? "line" : "bar",
    data: {
      labels: buckets.map((b) => b.bucket),
      datasets,
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: isLineOrArea ? { mode: "index", intersect: false } : undefined,
      plugins: {
        legend: {
          labels: { color: "#2C2A29", font: { family: "Plus Jakarta Sans", size: 11, weight: "600" }, boxWidth: 12 },
        },
        tooltip: {
          ...ANALYTICS_TOOLTIP_STYLE,
          callbacks: {
            afterBody: (items) => {
              const idx = items[0]?.dataIndex;
              const b = idx != null ? buckets[idx] : null;
              return b ? `Bin Total: ${b.count.toLocaleString()} leads` : "";
            },
            label: (ctx) => `${ctx.dataset.label}: ${Number(ctx.parsed.y).toLocaleString()} leads`,
          },
        },
      },
      scales: {
        x: {
          stacked: !isLineOrArea,
          ticks: { color: "#2C2A29", font: { family: "JetBrains Mono", size: 10 } },
          grid: { display: false },
        },
        y: {
          stacked: !isLineOrArea,
          beginAtZero: true,
          ticks: { color: "#716B64", font: { family: "JetBrains Mono", size: 10 } },
          grid: { color: "#DCD5CD" },
        },
      },
    },
  });
}

/* ==========================================================================
   7. SETTINGS MODAL
   ========================================================================== */
function initSettingsModal() {
  settingsBtn.addEventListener("click", () => {
    apiBaseInput.value = API_BASE;
    settingsModal.classList.remove("hidden");
  });

  modalCloseBtn.addEventListener("click", () => {
    settingsModal.classList.add("hidden");
  });

  settingsModal.addEventListener("click", (e) => {
    if (e.target === settingsModal) {
      settingsModal.classList.add("hidden");
    }
  });

  btnSaveSettings.addEventListener("click", () => {
    const newBase = apiBaseInput.value.trim().replace(/\/+$/, "");
    API_BASE = newBase;
    showToast(API_BASE ? `API target updated to ${API_BASE}` : "API target set to relative same-origin", "info");
    initHealthCheck();
    settingsModal.classList.add("hidden");
  });
}

/* ==========================================================================
   8. TOAST NOTIFICATIONS
   ========================================================================== */
function showToast(message, type = "info") {
  const toast = document.createElement("div");
  toast.className = `toast-item ${type}`;

  const icon = document.createElement("span");
  icon.textContent = type === "error" ? "⚠" : (type === "success" ? "✓" : "ℹ");
  
  const text = document.createElement("span");
  text.textContent = message;

  toast.appendChild(icon);
  toast.appendChild(text);
  toastStack.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transform = "translateX(40px)";
    toast.style.transition = "all 0.3s ease";
    setTimeout(() => toast.remove(), 300);
  }, 4000);
}
