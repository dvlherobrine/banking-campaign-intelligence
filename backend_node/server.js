const fs = require("fs");
const path = require("path");
const express = require("express");
const cors = require("cors");
const multer = require("multer");
const { parse } = require("csv-parse/sync");
const ort = require("onnxruntime-node");
const { pool, initDb } = require("./db");

const BASE_DIR = path.resolve(__dirname, "..");
const FRONTEND_DIR = path.join(BASE_DIR, "frontend");
const MODEL_PATH = path.join(BASE_DIR, "models", "banking_campaign_model.onnx");
const META_PATH = path.join(BASE_DIR, "models", "model_metadata.json");
const PORT = Number(process.env.PORT || 8000);
const HOST = process.env.HOST || "127.0.0.1";

if (!fs.existsSync(MODEL_PATH)) {
  throw new Error(`ONNX model not found at ${MODEL_PATH}`);
}
if (!fs.existsSync(META_PATH)) {
  throw new Error(`Model metadata not found at ${META_PATH}`);
}

const metadata = JSON.parse(fs.readFileSync(META_PATH, "utf-8"));
const THRESHOLD = Number(metadata.threshold);
const FEATURE_NAMES = metadata.feature_names;
const CATEGORICAL_FIELDS = new Set(metadata.categorical_features);
const ONNX_INPUT_MAP = metadata.onnx_input_map || Object.fromEntries(FEATURE_NAMES.map((f) => [f, f]));
const PROBS_OUTPUT_NAME = (metadata.onnx_output_names && metadata.onnx_output_names[1]) || "probabilities";

let ortSession = null;

const app = express();
app.use(
  cors({
    origin: "*",
    credentials: true,
    methods: ["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allowedHeaders: ["*"],
  })
);
app.use(express.json({ limit: "5mb" }));

// Prevent browser caching on all /ui responses
app.use("/ui", (req, res, next) => {
  res.setHeader("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0");
  next();
});

if (fs.existsSync(FRONTEND_DIR)) {
  app.use("/ui", express.static(FRONTEND_DIR));
}

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 50 * 1024 * 1024 },
});

function normalizeCat(val) {
  return String(val == null ? "" : val).trim().toLowerCase();
}

function safeInt(val) {
  if (val == null || val === "") return null;
  const num = Number(val);
  return Number.isFinite(num) ? Math.trunc(num) : null;
}

function safeStr(val) {
  if (val == null) return "";
  const s = String(val).trim();
  return ["nan", "none", "null", ""].includes(s.toLowerCase()) ? "" : s;
}

async function runOnnxBatch(rows) {
  if (!ortSession) {
    throw new Error("ONNX session is not initialized.");
  }
  const n = rows.length;
  const feeds = {};

  for (const feat of FEATURE_NAMES) {
    const tensorName = ONNX_INPUT_MAP[feat] || feat;
    if (CATEGORICAL_FIELDS.has(feat)) {
      const arr = rows.map((r) => String(r[feat]));
      feeds[tensorName] = new ort.Tensor("string", arr, [n, 1]);
    } else {
      const arr = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        arr[i] = Number(rows[i][feat]);
      }
      feeds[tensorName] = new ort.Tensor("float32", arr, [n, 1]);
    }
  }

  const results = await ortSession.run(feeds);
  const probsTensor = results[PROBS_OUTPUT_NAME] || results[Object.keys(results)[1]];
  const data = probsTensor.data;
  const probs = new Array(n);
  for (let i = 0; i < n; i++) {
    probs[i] = Number(data[i * 2 + 1]);
  }
  return probs;
}

function detectDelimiter(csvText) {
  const firstLine = (csvText.split(/\r?\n/).find((l) => l.trim().length > 0) || "").trim();
  const semiCount = (firstLine.match(/;/g) || []).length;
  const commaCount = (firstLine.match(/,/g) || []).length;
  if (semiCount > 0 && semiCount >= commaCount) {
    return ";";
  }
  if (commaCount > 0) {
    return ",";
  }
  return null;
}

// Root redirect -> /ui/
app.get("/", (req, res) => {
  res.redirect("/ui/");
});

// Health endpoint
app.get("/health", (req, res) => {
  res.json({
    status: "healthy",
    model_loaded: ortSession !== null,
    model_type: metadata.model_type || "GradientBoostingClassifier",
    threshold: Number(THRESHOLD.toFixed(5)),
    expected_features_count: FEATURE_NAMES.length,
    runtime: "node-express-onnx",
  });
});

/* ==========================================================================
   DATABASE-FIRST RELATIONAL API ENDPOINTS (/api/*)
   ========================================================================== */

function validateRelationalModelInputs(cust, sample) {
  const missing = [];
  const checkStr = (val, name) => {
    if (typeof val !== "string" || !val.trim()) missing.push(name);
  };
  const checkNum = (val, name, min = -Infinity, max = Infinity) => {
    if (val === null || val === undefined || val === "") {
      missing.push(name);
      return;
    }
    const n = Number(val);
    if (!Number.isFinite(n) || n < min || n > max) missing.push(name);
  };

  checkNum(cust.age, "age", 18, 100);
  checkStr(cust.job, "job");
  checkStr(cust.marital, "marital");
  checkStr(cust.education, "education");
  checkStr(cust.default_status, "default_status");
  checkStr(cust.housing, "housing");
  checkStr(cust.loan, "loan");

  checkStr(sample.contact, "contact");
  checkStr(sample.month, "month");
  checkStr(sample.day_of_week, "day_of_week");
  checkNum(sample.pdays, "pdays");
  checkNum(sample.previous, "previous", 0);
  checkStr(sample.poutcome, "poutcome");
  checkNum(sample.emp_var_rate, "emp_var_rate");
  checkNum(sample.cons_price_idx, "cons_price_idx");
  checkNum(sample.cons_conf_idx, "cons_conf_idx");
  checkNum(sample.euribor3m, "euribor3m");
  checkNum(sample.nr_employed, "nr_employed");

  return missing;
}

function buildOnnxRowFromDb(cust, sample) {
  const rawPdays = Math.trunc(Number(sample.pdays));
  const prevContacted = rawPdays !== 999 ? 1 : 0;
  return {
    age: Math.trunc(Number(cust.age)),
    job: normalizeCat(cust.job),
    marital: normalizeCat(cust.marital),
    education: normalizeCat(cust.education),
    default: normalizeCat(cust.default_status),
    housing: normalizeCat(cust.housing),
    loan: normalizeCat(cust.loan),
    contact: normalizeCat(sample.contact),
    month: normalizeCat(sample.month),
    day_of_week: normalizeCat(sample.day_of_week),
    pdays: rawPdays === 999 ? 0 : rawPdays,
    previous: Math.trunc(Number(sample.previous)),
    poutcome: normalizeCat(sample.poutcome),
    "emp.var.rate": Number(sample.emp_var_rate),
    "cons.price.idx": Number(sample.cons_price_idx),
    "cons.conf.idx": Number(sample.cons_conf_idx),
    euribor3m: Number(sample.euribor3m),
    "nr.employed": Number(sample.nr_employed),
    previously_contacted: prevContacted,
  };
}

function buildBankingRecommendations(cust, sample, pred) {
  const recs = [];
  if (!sample) return recs;

  const euribor = Number(sample.euribor3m);
  if (euribor <= 1.5) {
    recs.push({
      category: "Interest Rate Sensitivity",
      priority: "high",
      message: `Low Euribor 3M (${euribor.toFixed(3)}%) historically boosts term-deposit demand; pitch fixed-rate lock-in products before further rate cuts.`,
    });
  } else if (euribor >= 4.0) {
    recs.push({
      category: "Interest Rate Sensitivity",
      priority: "medium",
      message: `Elevated Euribor 3M (${euribor.toFixed(3)}%) increases yield competition; highlight loyalty bonus tiers or flexible liquidity deposits.`,
    });
  } else {
    recs.push({
      category: "Interest Rate Sensitivity",
      priority: "medium",
      message: `Moderate Euribor 3M (${euribor.toFixed(3)}%); emphasize guaranteed capital preservation alongside competitive fixed-term APY.`,
    });
  }

  const poutcome = normalizeCat(sample.poutcome);
  if (poutcome === "success") {
    recs.push({
      category: "Prior Campaign Outcome",
      priority: "high",
      message: "Customer subscribed in a prior campaign (strongest positive behavioral signal); prioritize immediate warm-renewal outreach.",
    });
  } else if (poutcome === "failure") {
    recs.push({
      category: "Prior Campaign Outcome",
      priority: "medium",
      message: "Previous campaign attempt did not convert; lead with updated promotional terms rather than repeating the earlier script.",
    });
  } else {
    recs.push({
      category: "Prior Campaign Outcome",
      priority: "low",
      message: "No prior campaign history on file; start with concise product discovery and short-tenor introductory deposit options.",
    });
  }

  const hasHousing = normalizeCat(cust.housing) === "yes";
  const hasLoan = normalizeCat(cust.loan) === "yes";
  if (hasHousing && !hasLoan) {
    recs.push({
      category: "Liability & Bundle Profile",
      priority: "medium",
      message: "Existing mortgage holder without personal loan debt; offer an automated savings sweep linked to their housing account.",
    });
  } else if (hasLoan) {
    recs.push({
      category: "Liability & Bundle Profile",
      priority: "low",
      message: "Active personal loan detected; position low-minimum recurring deposits rather than large lump-sum commitments.",
    });
  }

  if (normalizeCat(sample.contact) === "telephone") {
    recs.push({
      category: "Channel Optimization",
      priority: "medium",
      message: "Latest contact used fixed landline; switch outreach to cellular mobile channel, which converts at nearly 3x landline rates.",
    });
  }

  if (!pred) {
    recs.unshift({
      category: "Pending Scoring",
      priority: "high",
      message: "Latest campaign sample has not been scored yet — click 'Analyze' to compute live ONNX conversion propensity.",
    });
  } else if (pred.prioritize_customer) {
    recs.unshift({
      category: "Action Verdict",
      priority: "high",
      message: `Propensity ${(pred.subscription_probability * 100).toFixed(2)}% exceeds threshold (${(pred.threshold * 100).toFixed(2)}%) — route to priority telemarketing queue.`,
    });
  } else {
    recs.unshift({
      category: "Action Verdict",
      priority: "low",
      message: `Propensity ${(pred.subscription_probability * 100).toFixed(2)}% is below threshold (${(pred.threshold * 100).toFixed(2)}%) — nurture via digital email/SMS instead of live call.`,
    });
  }

  return recs;
}

function formatSampleAndPrediction(r) {
  const hasPred = r.prediction_id !== null && r.prediction_id !== undefined;
  return {
    sample_id: r.sample_id,
    customer_id: r.customer_id,
    sample_date: r.sample_date ? new Date(r.sample_date).toISOString() : null,
    contact: r.contact,
    month: r.month,
    day_of_week: r.day_of_week,
    pdays: r.pdays,
    previously_contacted: Boolean(r.previously_contacted),
    previous: r.previous,
    poutcome: r.poutcome,
    emp_var_rate: r.emp_var_rate,
    cons_price_idx: r.cons_price_idx,
    cons_conf_idx: r.cons_conf_idx,
    euribor3m: r.euribor3m,
    nr_employed: r.nr_employed,
    notes: r.notes || null,
    prediction_id: hasPred ? r.prediction_id : null,
    subscription_probability: hasPred ? Number(r.subscription_probability) : null,
    prediction: hasPred ? r.prediction : null,
    prioritize_customer: hasPred ? Boolean(r.prioritize_customer) : null,
    threshold: hasPred ? Number(r.threshold) : null,
    analyzed_at: hasPred && r.analyzed_at ? new Date(r.analyzed_at).toISOString() : null,
    status_label: !hasPred
      ? "Pending Analysis"
      : r.prioritize_customer
        ? "Prioritize Call"
        : "Standard Follow-Up",
  };
}

// 1. GET /api/customers — Dashboard table defaulting to latest sample per customer
app.get("/api/customers", async (req, res) => {
  try {
    const search = String(req.query.search || "").trim();
    const status = String(req.query.status || "all").trim().toLowerCase();

    const baseJoinSql = `
      FROM customers c
      LEFT JOIN (
        SELECT
          cs.*,
          ROW_NUMBER() OVER (PARTITION BY cs.customer_id ORDER BY cs.sample_date DESC, cs.id DESC) AS rn,
          COUNT(*) OVER (PARTITION BY cs.customer_id) AS total_samples
        FROM campaign_samples cs
      ) ls ON ls.customer_id = c.id AND ls.rn = 1
      LEFT JOIN predictions p ON p.id = (
        SELECT MAX(p2.id) FROM predictions p2 WHERE p2.sample_id = ls.id
      )
    `;

    const whereClauses = [];
    const params = [];

    if (search) {
      whereClauses.push("(c.customer_code LIKE ? OR c.full_name LIKE ?)");
      const likeTerm = `%${search}%`;
      params.push(likeTerm, likeTerm);
    }

    if (status === "pending") {
      whereClauses.push("p.id IS NULL");
    } else if (status === "prioritize") {
      whereClauses.push("p.prioritize_customer = 1");
    } else if (status === "standard") {
      whereClauses.push("p.id IS NOT NULL AND p.prioritize_customer = 0");
    }

    const whereSql = whereClauses.length ? `WHERE ${whereClauses.join(" AND ")}` : "";

    const [rows] = await pool.query(
      `SELECT
        c.id, c.customer_code, c.full_name, c.age, c.job, c.marital, c.education,
        c.default_status, c.housing, c.loan, c.created_at,
        ls.id AS sample_id, ls.sample_date, ls.contact, ls.month, ls.day_of_week,
        ls.pdays, ls.previously_contacted, ls.previous, ls.poutcome,
        ls.emp_var_rate, ls.cons_price_idx, ls.cons_conf_idx, ls.euribor3m, ls.nr_employed,
        ls.notes, COALESCE(ls.total_samples, 0) AS total_samples,
        p.id AS prediction_id, p.subscription_probability, p.prediction,
        p.prioritize_customer, p.threshold, p.analyzed_at
      ${baseJoinSql}
      ${whereSql}
      ORDER BY ls.sample_date DESC, c.id DESC`,
      params
    );

    const [[summaryRow]] = await pool.query(
      `SELECT
        COUNT(*) AS total_customers,
        SUM(CASE WHEN p.id IS NULL THEN 1 ELSE 0 END) AS pending_count,
        SUM(CASE WHEN p.prioritize_customer = 1 THEN 1 ELSE 0 END) AS prioritize_count,
        SUM(CASE WHEN p.id IS NOT NULL AND p.prioritize_customer = 0 THEN 1 ELSE 0 END) AS standard_count
      ${baseJoinSql}`
    );

    const items = rows.map((r) => {
      const hasPred = r.prediction_id !== null && r.prediction_id !== undefined;
      return {
        id: r.id,
        customer_code: r.customer_code,
        full_name: r.full_name,
        age: r.age,
        job: r.job,
        marital: r.marital,
        education: r.education,
        default_status: r.default_status,
        housing: r.housing,
        loan: r.loan,
        created_at: r.created_at ? new Date(r.created_at).toISOString() : null,
        total_samples: Number(r.total_samples || 0),
        latest_sample_id: r.sample_id || null,
        latest_sample_date: r.sample_date ? new Date(r.sample_date).toISOString() : null,
        contact: r.contact || null,
        month: r.month || null,
        day_of_week: r.day_of_week || null,
        pdays: r.pdays ?? null,
        previously_contacted: r.previously_contacted != null ? Boolean(r.previously_contacted) : null,
        previous: r.previous ?? null,
        poutcome: r.poutcome || null,
        emp_var_rate: r.emp_var_rate ?? null,
        cons_price_idx: r.cons_price_idx ?? null,
        cons_conf_idx: r.cons_conf_idx ?? null,
        euribor3m: r.euribor3m ?? null,
        nr_employed: r.nr_employed ?? null,
        notes: r.notes || null,
        subscription_probability: hasPred ? Number(r.subscription_probability) : null,
        prediction: hasPred ? r.prediction : null,
        prioritize_customer: hasPred ? Boolean(r.prioritize_customer) : null,
        threshold: hasPred ? Number(r.threshold) : null,
        analyzed_at: hasPred && r.analyzed_at ? new Date(r.analyzed_at).toISOString() : null,
        status_label: !hasPred
          ? "Pending Analysis"
          : r.prioritize_customer
            ? "Prioritize Call"
            : "Standard Follow-Up",
      };
    });

    return res.json({
      db_connected: true,
      total: items.length,
      summary: {
        total_customers: Number(summaryRow.total_customers || 0),
        pending_count: Number(summaryRow.pending_count || 0),
        prioritize_count: Number(summaryRow.prioritize_count || 0),
        standard_count: Number(summaryRow.standard_count || 0),
      },
      items,
    });
  } catch (err) {
    console.error("[ERROR] GET /api/customers failed:", err.message);
    return res.status(503).json({
      db_connected: false,
      detail: `Database unavailable: ${err.message}`,
    });
  }
});

// 2. POST /api/analyze/:customerId — Validate 18 features from MySQL, run ONNX, upsert predictions
app.post("/api/analyze/:customerId", async (req, res) => {
  const customerId = parseInt(req.params.customerId, 10);
  if (!Number.isFinite(customerId) || customerId < 1) {
    return res.status(400).json({ detail: "Invalid customerId parameter." });
  }

  let conn = null;
  try {
    conn = await pool.getConnection();
    const [custRows] = await conn.query("SELECT * FROM customers WHERE id = ? LIMIT 1", [customerId]);
    if (!custRows.length) {
      return res.status(404).json({ detail: `Customer ID ${customerId} not found.` });
    }
    const cust = custRows[0];

    const [sampleRows] = await conn.query(
      "SELECT * FROM campaign_samples WHERE customer_id = ? ORDER BY sample_date DESC, id DESC LIMIT 1",
      [customerId]
    );
    if (!sampleRows.length) {
      return res.status(404).json({ detail: `No campaign samples found for customer ID ${customerId}.` });
    }
    const sample = sampleRows[0];

    const missingFields = validateRelationalModelInputs(cust, sample);
    if (missingFields.length > 0) {
      return res.status(400).json({
        detail: {
          message: "Missing or invalid required model parameters in MySQL.",
          missing_fields: missingFields,
        },
      });
    }

    const inferRow = buildOnnxRowFromDb(cust, sample);
    const [prob] = await runOnnxBatch([inferRow]);
    const isHigh = prob >= THRESHOLD;
    const predictionLabel = isHigh ? "Yes" : "No";
    const roundedProb = Number(prob.toFixed(4));
    const roundedThreshold = Number(THRESHOLD.toFixed(5));
    const nowUtc = new Date();

    await conn.beginTransaction();
    const [existingPreds] = await conn.query(
      "SELECT id FROM predictions WHERE sample_id = ? ORDER BY id DESC LIMIT 1",
      [sample.id]
    );

    if (existingPreds.length > 0) {
      await conn.query(
        `UPDATE predictions
         SET subscription_probability = ?, prediction = ?, prioritize_customer = ?, threshold = ?, analyzed_at = ?
         WHERE id = ?`,
        [roundedProb, predictionLabel, isHigh ? 1 : 0, roundedThreshold, nowUtc, existingPreds[0].id]
      );
    } else {
      await conn.query(
        `INSERT INTO predictions (sample_id, subscription_probability, prediction, prioritize_customer, threshold, analyzed_at)
         VALUES (?, ?, ?, ?, ?, ?)`,
        [sample.id, roundedProb, predictionLabel, isHigh ? 1 : 0, roundedThreshold, nowUtc]
      );
    }
    await conn.commit();

    return res.json({
      customer_id: cust.id,
      sample_id: sample.id,
      subscription_probability: roundedProb,
      prediction: predictionLabel,
      prioritize_customer: isHigh,
      threshold: roundedThreshold,
      analyzed_at: nowUtc.toISOString(),
    });
  } catch (err) {
    if (conn) {
      try {
        await conn.rollback();
      } catch (_) {}
    }
    console.error(`[ERROR] POST /api/analyze/${customerId} failed:`, err.message);
    return res.status(500).json({ detail: `Analysis failed: ${err.message}` });
  } finally {
    if (conn) conn.release();
  }
});

// 3. GET /api/customers/:customerId/details — Profile, latest sample + recommendations, chronological & reverse history
app.get("/api/customers/:customerId/details", async (req, res) => {
  const customerId = parseInt(req.params.customerId, 10);
  if (!Number.isFinite(customerId) || customerId < 1) {
    return res.status(400).json({ detail: "Invalid customerId parameter." });
  }

  try {
    const [custRows] = await pool.query("SELECT * FROM customers WHERE id = ? LIMIT 1", [customerId]);
    if (!custRows.length) {
      return res.status(404).json({ detail: `Customer ID ${customerId} not found.` });
    }
    const cust = custRows[0];

    const [sampleRows] = await pool.query(
      `SELECT
        cs.id AS sample_id, cs.customer_id, cs.sample_date, cs.contact, cs.month, cs.day_of_week,
        cs.pdays, cs.previously_contacted, cs.previous, cs.poutcome,
        cs.emp_var_rate, cs.cons_price_idx, cs.cons_conf_idx, cs.euribor3m, cs.nr_employed,
        cs.notes,
        p.id AS prediction_id, p.subscription_probability, p.prediction,
        p.prioritize_customer, p.threshold, p.analyzed_at
      FROM campaign_samples cs
      LEFT JOIN predictions p ON p.id = (
        SELECT MAX(p2.id) FROM predictions p2 WHERE p2.sample_id = cs.id
      )
      WHERE cs.customer_id = ?
      ORDER BY cs.sample_date ASC, cs.id ASC`,
      [customerId]
    );

    const historyAsc = sampleRows.map(formatSampleAndPrediction);
    const historyDesc = [...historyAsc].reverse();
    const latestEntry = historyDesc.length > 0 ? historyDesc[0] : null;
    const latestRawSample = sampleRows.length > 0 ? sampleRows[sampleRows.length - 1] : null;

    const latestPred =
      latestEntry && latestEntry.prediction !== null
        ? {
            subscription_probability: latestEntry.subscription_probability,
            prediction: latestEntry.prediction,
            prioritize_customer: latestEntry.prioritize_customer,
            threshold: latestEntry.threshold,
          }
        : null;

    const recommendations = buildBankingRecommendations(cust, latestRawSample, latestPred);

    return res.json({
      customer: {
        id: cust.id,
        customer_code: cust.customer_code,
        full_name: cust.full_name,
        age: cust.age,
        job: cust.job,
        marital: cust.marital,
        education: cust.education,
        default_status: cust.default_status,
        housing: cust.housing,
        loan: cust.loan,
        created_at: cust.created_at ? new Date(cust.created_at).toISOString() : null,
      },
      latest_sample: latestEntry
        ? {
            ...latestEntry,
            recommendations,
          }
        : null,
      history: historyAsc,
      history_desc: historyDesc,
    });
  } catch (err) {
    console.error(`[ERROR] GET /api/customers/${customerId}/details failed:`, err.message);
    return res.status(500).json({ detail: `Failed to fetch customer details: ${err.message}` });
  }
});

// 4. POST /api/samples — Add sample for existing customer or create new customer + first sample
app.post("/api/samples", async (req, res) => {
  const body = req.body || {};
  const hasCustomerId =
    body.customer_id !== undefined && body.customer_id !== null && String(body.customer_id).trim() !== "";

  const pick = (...keys) => {
    for (const k of keys) {
      if (body[k] !== undefined && body[k] !== null && body[k] !== "") return body[k];
    }
    return undefined;
  };

  // Validate sample fields (supporting both snake_case and dotted model keys)
  const sampleFields = {
    contact: pick("contact"),
    month: pick("month"),
    day_of_week: pick("day_of_week"),
    pdays: pick("pdays"),
    previous: pick("previous"),
    poutcome: pick("poutcome"),
    emp_var_rate: pick("emp_var_rate", "emp.var.rate"),
    cons_price_idx: pick("cons_price_idx", "cons.price.idx"),
    cons_conf_idx: pick("cons_conf_idx", "cons.conf.idx"),
    euribor3m: pick("euribor3m"),
    nr_employed: pick("nr_employed", "nr.employed"),
  };

  for (const k of ["contact", "month", "day_of_week", "poutcome"]) {
    if (typeof sampleFields[k] !== "string" || !sampleFields[k].trim()) {
      return res.status(400).json({ detail: `Invalid or missing categorical field '${k}'.` });
    }
  }
  for (const k of ["pdays", "previous", "emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed"]) {
    if (sampleFields[k] === undefined || !Number.isFinite(Number(sampleFields[k]))) {
      return res.status(400).json({ detail: `Invalid or missing numeric field '${k}'.` });
    }
  }
  if (Number(sampleFields.previous) < 0) {
    return res.status(400).json({ detail: "Field 'previous' must be >= 0." });
  }

  let sampleDate = body.sample_date ? new Date(body.sample_date) : new Date();
  if (Number.isNaN(sampleDate.getTime())) {
    return res.status(400).json({ detail: "Invalid 'sample_date' timestamp." });
  }

  const rawPdays = Math.trunc(Number(sampleFields.pdays));
  const previouslyContacted = rawPdays !== 999 ? 1 : 0;
  const analyzeNow = body.analyze_now === true || body.analyze_now === "true";

  let conn = null;
  try {
    conn = await pool.getConnection();
    await conn.beginTransaction();

    let cust;
    if (hasCustomerId) {
      const custId = parseInt(body.customer_id, 10);
      if (!Number.isFinite(custId) || custId < 1) {
        await conn.rollback();
        return res.status(400).json({ detail: "Invalid 'customer_id'." });
      }
      const [custRows] = await conn.query("SELECT * FROM customers WHERE id = ? LIMIT 1", [custId]);
      if (!custRows.length) {
        await conn.rollback();
        return res.status(404).json({ detail: `Customer ID ${custId} not found.` });
      }
      cust = custRows[0];
    } else {
      const fullName = String(pick("full_name") || "").trim();
      const ageNum = Number(pick("age"));
      const job = normalizeCat(pick("job"));
      const marital = normalizeCat(pick("marital"));
      const education = normalizeCat(pick("education"));
      const defaultStatus = normalizeCat(pick("default_status", "default"));
      const housing = normalizeCat(pick("housing"));
      const loan = normalizeCat(pick("loan"));

      if (!fullName) {
        await conn.rollback();
        return res.status(400).json({ detail: "Field 'full_name' is required when creating a new customer." });
      }
      if (!Number.isFinite(ageNum) || ageNum < 18 || ageNum > 100) {
        await conn.rollback();
        return res.status(400).json({ detail: "Field 'age' must be between 18 and 100." });
      }
      for (const [k, v] of Object.entries({ job, marital, education, default_status: defaultStatus, housing, loan })) {
        if (!v) {
          await conn.rollback();
          return res.status(400).json({ detail: `Invalid or missing customer field '${k}'.` });
        }
      }

      const [[maxCodeRow]] = await conn.query(
        "SELECT COALESCE(MAX(CAST(SUBSTRING(customer_code, 6) AS UNSIGNED)), 1000) AS max_num FROM customers WHERE customer_code LIKE 'CUST-%'"
      );
      const nextNum = Math.max(1000, Number(maxCodeRow.max_num || 1000)) + 1;
      const newCode = `CUST-${nextNum}`;

      const [custRes] = await conn.query(
        `INSERT INTO customers (
          customer_code, full_name, age, job, marital, education, default_status, housing, loan
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
        [newCode, fullName, Math.trunc(ageNum), job, marital, education, defaultStatus, housing, loan]
      );

      cust = {
        id: custRes.insertId,
        customer_code: newCode,
        full_name: fullName,
        age: Math.trunc(ageNum),
        job,
        marital,
        education,
        default_status: defaultStatus,
        housing,
        loan,
      };
    }

    const sampleObj = {
      contact: normalizeCat(sampleFields.contact),
      month: normalizeCat(sampleFields.month),
      day_of_week: normalizeCat(sampleFields.day_of_week),
      pdays: rawPdays,
      previously_contacted: previouslyContacted,
      previous: Math.trunc(Number(sampleFields.previous)),
      poutcome: normalizeCat(sampleFields.poutcome),
      emp_var_rate: Number(sampleFields.emp_var_rate),
      cons_price_idx: Number(sampleFields.cons_price_idx),
      cons_conf_idx: Number(sampleFields.cons_conf_idx),
      euribor3m: Number(sampleFields.euribor3m),
      nr_employed: Number(sampleFields.nr_employed),
      notes: body.notes ? String(body.notes).trim().slice(0, 255) : null,
    };

    const [sampleRes] = await conn.query(
      `INSERT INTO campaign_samples (
        customer_id, sample_date, contact, month, day_of_week,
        pdays, previously_contacted, previous, poutcome,
        emp_var_rate, cons_price_idx, cons_conf_idx, euribor3m, nr_employed, notes
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      [
        cust.id,
        sampleDate,
        sampleObj.contact,
        sampleObj.month,
        sampleObj.day_of_week,
        sampleObj.pdays,
        sampleObj.previously_contacted,
        sampleObj.previous,
        sampleObj.poutcome,
        sampleObj.emp_var_rate,
        sampleObj.cons_price_idx,
        sampleObj.cons_conf_idx,
        sampleObj.euribor3m,
        sampleObj.nr_employed,
        sampleObj.notes,
      ]
    );
    const sampleId = sampleRes.insertId;

    let predictionResult = null;
    if (analyzeNow) {
      const inferRow = buildOnnxRowFromDb(cust, sampleObj);
      const [prob] = await runOnnxBatch([inferRow]);
      const isHigh = prob >= THRESHOLD;
      const predictionLabel = isHigh ? "Yes" : "No";
      const roundedProb = Number(prob.toFixed(4));
      const roundedThreshold = Number(THRESHOLD.toFixed(5));
      const analyzedAt = new Date();

      await conn.query(
        `INSERT INTO predictions (sample_id, subscription_probability, prediction, prioritize_customer, threshold, analyzed_at)
         VALUES (?, ?, ?, ?, ?, ?)`,
        [sampleId, roundedProb, predictionLabel, isHigh ? 1 : 0, roundedThreshold, analyzedAt]
      );

      predictionResult = {
        subscription_probability: roundedProb,
        prediction: predictionLabel,
        prioritize_customer: isHigh,
        threshold: roundedThreshold,
        analyzed_at: analyzedAt.toISOString(),
      };
    }

    await conn.commit();

    return res.status(201).json({
      customer_id: cust.id,
      customer_code: cust.customer_code,
      full_name: cust.full_name,
      sample_id: sampleId,
      sample_date: sampleDate.toISOString(),
      analyzed: analyzeNow,
      prediction: predictionResult,
    });
  } catch (err) {
    if (conn) {
      try {
        await conn.rollback();
      } catch (_) {}
    }
    console.error("[ERROR] POST /api/samples failed:", err.message);
    return res.status(500).json({ detail: `Failed to save sample: ${err.message}` });
  } finally {
    if (conn) conn.release();
  }
});

// Single-customer prediction + MySQL persistence
app.post("/predict", async (req, res) => {
  try {
    const body = req.body || {};
    const requiredNumeric = [
      "age", "pdays", "previous", "emp.var.rate",
      "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
    ];
    const requiredCategorical = Array.from(CATEGORICAL_FIELDS);

    for (const f of requiredNumeric) {
      if (body[f] === undefined || body[f] === null || body[f] === "" || !Number.isFinite(Number(body[f]))) {
        return res.status(400).json({ detail: `Invalid or missing numeric field '${f}'.` });
      }
    }
    const ageVal = Number(body.age);
    if (ageVal < 18 || ageVal > 100) {
      return res.status(400).json({ detail: "Field 'age' must be between 18 and 100." });
    }
    if (Number(body.previous) < 0) {
      return res.status(400).json({ detail: "Field 'previous' must be >= 0." });
    }
    for (const f of requiredCategorical) {
      if (typeof body[f] !== "string" || !body[f].trim()) {
        return res.status(400).json({ detail: `Invalid or missing categorical field '${f}'.` });
      }
    }

    const rawPdays = Math.trunc(Number(body.pdays));
    const prevContacted =
      body.previously_contacted !== undefined && body.previously_contacted !== null
        ? Number(body.previously_contacted)
        : rawPdays !== 999
          ? 1
          : 0;

    const inferRow = {
      age: Math.trunc(ageVal),
      job: normalizeCat(body.job),
      marital: normalizeCat(body.marital),
      education: normalizeCat(body.education),
      default: normalizeCat(body.default),
      housing: normalizeCat(body.housing),
      loan: normalizeCat(body.loan),
      contact: normalizeCat(body.contact),
      month: normalizeCat(body.month),
      day_of_week: normalizeCat(body.day_of_week),
      pdays: rawPdays === 999 ? 0 : rawPdays,
      previous: Math.trunc(Number(body.previous)),
      poutcome: normalizeCat(body.poutcome),
      "emp.var.rate": Number(body["emp.var.rate"]),
      "cons.price.idx": Number(body["cons.price.idx"]),
      "cons.conf.idx": Number(body["cons.conf.idx"]),
      euribor3m: Number(body.euribor3m),
      "nr.employed": Number(body["nr.employed"]),
      previously_contacted: prevContacted,
    };

    const [prob] = await runOnnxBatch([inferRow]);
    const isHigh = prob >= THRESHOLD;
    const predictionLabel = isHigh ? "Yes" : "No";
    const roundedProb = Number(prob.toFixed(4));
    const roundedThreshold = Number(THRESHOLD.toFixed(5));

    let customerId = null;
    let conn = null;
    try {
      const nowUtc = new Date();
      conn = await pool.getConnection();
      await conn.beginTransaction();

      const [custRes] = await conn.query(
        `INSERT INTO legacy_customers (
          age, job, marital, education, default_status, housing, loan,
          contact, month, day_of_week, pdays, previous, poutcome,
          emp_var_rate, cons_price_idx, cons_conf_idx, euribor3m, nr_employed,
          actual_subscribed, source, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
        [
          inferRow.age,
          inferRow.job,
          inferRow.marital,
          inferRow.education,
          inferRow.default,
          inferRow.housing,
          inferRow.loan,
          inferRow.contact,
          inferRow.month,
          inferRow.day_of_week,
          rawPdays,
          inferRow.previous,
          inferRow.poutcome,
          inferRow["emp.var.rate"],
          inferRow["cons.price.idx"],
          inferRow["cons.conf.idx"],
          inferRow.euribor3m,
          inferRow["nr.employed"],
          null,
          "single_ui",
          nowUtc,
        ]
      );

      customerId = custRes.insertId;

      await conn.query(
        `INSERT INTO legacy_predictions (
          customer_id, subscription_probability, prediction, prioritize_customer, threshold, predicted_at
        ) VALUES (?, ?, ?, ?, ?, ?)`,
        [customerId, roundedProb, predictionLabel, isHigh ? 1 : 0, roundedThreshold, nowUtc]
      );

      await conn.commit();
    } catch (dbErr) {
      console.warn("[WARN] Failed to persist /predict record to MySQL:", dbErr.message);
      if (conn) {
        try {
          await conn.rollback();
        } catch (_) {}
      }
      customerId = null;
    } finally {
      if (conn) conn.release();
    }

    return res.json({
      customer_id: customerId,
      subscription_probability: roundedProb,
      prediction: predictionLabel,
      prioritize_customer: isHigh,
      threshold: roundedThreshold,
    });
  } catch (err) {
    console.error("[ERROR] /predict failed:", err);
    return res.status(400).json({ detail: `Prediction failed: ${err.message}` });
  }
});

// Bulk CSV scoring + transactional MySQL persistence
app.post("/predict/bulk", upload.single("file"), async (req, res) => {
  try {
    const file = req.file;
    if (!file || !file.originalname || !file.originalname.toLowerCase().endsWith(".csv")) {
      return res.status(400).json({ detail: "Please upload a CSV file." });
    }
    if (!file.buffer || file.buffer.length === 0) {
      return res.status(400).json({ detail: "Uploaded file is empty." });
    }

    const csvText = file.buffer.toString("utf-8").replace(/^\uFEFF/, "");
    const delimiter = detectDelimiter(csvText);
    if (!delimiter) {
      return res.status(400).json({
        detail: "Could not parse CSV columns. Please check that delimiter is ';' or ','.",
      });
    }

    const records = parse(csvText, {
      delimiter,
      columns: (header) => header.map((h) => String(h).trim()),
      skip_empty_lines: true,
      trim: true,
    });

    if (!records || records.length === 0) {
      return res.status(400).json({ detail: "CSV contains no customer records." });
    }

    const columnsPresent = new Set(Object.keys(records[0]));
    const hasPdays = columnsPresent.has("pdays");
    const missingColumns = FEATURE_NAMES.filter((col) => {
      if (col === "previously_contacted" && hasPdays && !columnsPresent.has("previously_contacted")) {
        return false;
      }
      return !columnsPresent.has(col);
    });
    if (!hasPdays) {
      const idx = missingColumns.indexOf("previously_contacted");
      if (idx !== -1) missingColumns.splice(idx, 1);
    }

    if (missingColumns.length > 0) {
      return res.status(400).json({
        detail: {
          message: "Missing required features.",
          missing_columns: missingColumns,
        },
      });
    }

    const inferRows = [];
    const metaRows = [];

    for (let i = 0; i < records.length; i++) {
      const raw = records[i];
      const rawPdaysNum = Number(raw.pdays);
      if (!Number.isFinite(rawPdaysNum)) {
        return res.status(400).json({
          detail: "Invalid or missing numeric values in required column 'pdays'.",
        });
      }
      const rawPdays = Math.trunc(rawPdaysNum);

      const row = {};
      for (const col of FEATURE_NAMES) {
        if (col === "previously_contacted") {
          row[col] =
            raw.previously_contacted !== undefined && raw.previously_contacted !== ""
              ? Number(raw.previously_contacted)
              : rawPdays !== 999
                ? 1
                : 0;
        } else if (col === "pdays") {
          row[col] = rawPdays === 999 ? 0 : rawPdays;
        } else if (CATEGORICAL_FIELDS.has(col)) {
          const val = safeStr(raw[col]).toLowerCase();
          if (!val) {
            return res.status(400).json({
              detail: `Missing values found in required categorical column '${col}'.`,
            });
          }
          row[col] = val;
        } else {
          const num = Number(raw[col]);
          if (raw[col] === "" || raw[col] === undefined || !Number.isFinite(num)) {
            return res.status(400).json({
              detail: `Invalid or missing numeric values in required column '${col}'.`,
            });
          }
          row[col] = num;
        }
      }

      const actualY = raw.y !== undefined ? safeStr(raw.y).toLowerCase() || null : null;

      inferRows.push(row);
      metaRows.push({
        insertion_order: i + 1,
        raw_pdays: rawPdays,
        actual_y: actualY,
        duration: safeInt(raw.duration),
        campaign: safeInt(raw.campaign),
      });
    }

    const probabilities = await runOnnxBatch(inferRows);

    let dbSaved = false;
    let conn = null;
    try {
      const nowUtc = new Date();
      conn = await pool.getConnection();
      await conn.beginTransaction();

      const customerValues = inferRows.map((r, idx) => [
        Math.trunc(r.age),
        r.job,
        r.marital,
        r.education,
        r.default,
        r.housing,
        r.loan,
        r.contact,
        r.month,
        r.day_of_week,
        metaRows[idx].raw_pdays,
        Math.trunc(r.previous),
        r.poutcome,
        r["emp.var.rate"],
        r["cons.price.idx"],
        r["cons.conf.idx"],
        r.euribor3m,
        r["nr.employed"],
        metaRows[idx].actual_y,
        "bulk_upload",
        nowUtc,
      ]);

      const [insertRes] = await conn.query(
        `INSERT INTO legacy_customers (
          age, job, marital, education, default_status, housing, loan,
          contact, month, day_of_week, pdays, previous, poutcome,
          emp_var_rate, cons_price_idx, cons_conf_idx, euribor3m, nr_employed,
          actual_subscribed, source, created_at
        ) VALUES ?`,
        [customerValues]
      );

      // In InnoDB with innodb_autoinc_lock_mode=1/2, multi-row insert allocates sequential IDs starting at insertId
      const firstId = insertRes.insertId;
      const roundedThreshold = Number(THRESHOLD.toFixed(5));
      const predValues = probabilities.map((prob, idx) => {
        const isHigh = prob >= THRESHOLD;
        return [
          firstId + idx,
          Number(prob.toFixed(4)),
          isHigh ? "Yes" : "No",
          isHigh ? 1 : 0,
          roundedThreshold,
          nowUtc,
        ];
      });

      await conn.query(
        `INSERT INTO legacy_predictions (
          customer_id, subscription_probability, prediction, prioritize_customer, threshold, predicted_at
        ) VALUES ?`,
        [predValues]
      );

      await conn.commit();
      dbSaved = true;
    } catch (dbErr) {
      console.warn("[WARN] Failed to persist /predict/bulk records to MySQL:", dbErr.message);
      if (conn) {
        try {
          await conn.rollback();
        } catch (_) {}
      }
    } finally {
      if (conn) conn.release();
    }

    const scored = inferRows.map((r, idx) => {
      const prob = probabilities[idx];
      const isHigh = prob >= THRESHOLD;
      return {
        _probRaw: prob,
        insertion_order: metaRows[idx].insertion_order,
        priority_rank: 0,
        age: Math.trunc(r.age),
        job: r.job,
        marital: r.marital,
        education: r.education,
        housing: r.housing,
        loan: r.loan,
        duration: metaRows[idx].duration,
        campaign: metaRows[idx].campaign,
        poutcome: r.poutcome,
        probability: Number((prob * 100).toFixed(2)),
        predicted_subscription: isHigh ? "Yes" : "No",
        verdict: isHigh ? "Prioritize Call" : "Standard Follow-Up",
      };
    });

    // Sort highest probability first (tie-breaking by insertion_order)
    scored.sort((a, b) => b._probRaw - a._probRaw || a.insertion_order - b.insertion_order);
    scored.forEach((item, idx) => {
      item.priority_rank = idx + 1;
      delete item._probRaw;
    });

    const totalScored = scored.length;
    const highPropCount = probabilities.filter((p) => p >= THRESHOLD).length;
    const lowPropCount = totalScored - highPropCount;
    const avgPropPct = Number(
      ((probabilities.reduce((acc, p) => acc + p, 0) / totalScored) * 100).toFixed(2)
    );

    return res.json({
      summary: {
        total_scored: totalScored,
        high_propensity_count: highPropCount,
        low_propensity_count: lowPropCount,
        avg_propensity_pct: avgPropPct,
        saved_to_db: dbSaved,
      },
      results: scored,
    });
  } catch (err) {
    console.error("[ERROR] /predict/bulk failed:", err);
    return res.status(400).json({ detail: `Prediction failed: ${err.message}` });
  }
});

// DB stats endpoint
app.get("/db/stats", async (req, res) => {
  try {
    const [[custCount]] = await pool.query("SELECT COUNT(*) AS cnt FROM legacy_customers");
    const [[predCount]] = await pool.query("SELECT COUNT(*) AS cnt FROM legacy_predictions");
    const [[highCount]] = await pool.query(
      "SELECT COUNT(*) AS cnt FROM legacy_predictions WHERE prioritize_customer = 1"
    );
    const [srcRows] = await pool.query(
      "SELECT source, COUNT(*) AS cnt FROM legacy_customers GROUP BY source"
    );

    const bySource = { csv_seed: 0, single_ui: 0, bulk_upload: 0 };
    for (const row of srcRows) {
      bySource[row.source] = Number(row.cnt);
    }

    return res.json({
      db_connected: true,
      total_customers: Number(custCount.cnt),
      total_predictions: Number(predCount.cnt),
      high_propensity_count: Number(highCount.cnt),
      by_source: bySource,
    });
  } catch (err) {
    console.warn("[WARN] Failed to query /db/stats from MySQL:", err.message);
    return res.json({
      db_connected: false,
      error: err.message,
      total_customers: 0,
      total_predictions: 0,
      high_propensity_count: 0,
      by_source: { csv_seed: 0, single_ui: 0, bulk_upload: 0 },
    });
  }
});

// Paginated & filterable customers + predictions endpoint
app.get("/customers", async (req, res) => {
  const pageParam = Math.max(parseInt(req.query.page || "1", 10) || 1, 1);
  const pageSizeParam = Math.min(
    Math.max(parseInt(req.query.limit || req.query.page_size || "20", 10) || 20, 1),
    100
  );
  const offsetParam =
    req.query.offset !== undefined
      ? Math.max(parseInt(req.query.offset, 10) || 0, 0)
      : (pageParam - 1) * pageSizeParam;

  try {
    const whereClauses = [];
    const params = [];

    if (req.query.source && String(req.query.source).trim()) {
      whereClauses.push("c.source = ?");
      params.push(String(req.query.source).trim());
    }

    if (req.query.prioritize_customer !== undefined && req.query.prioritize_customer !== "") {
      const rawPrio = String(req.query.prioritize_customer).trim().toLowerCase();
      if (rawPrio === "true" || rawPrio === "1") {
        whereClauses.push("p.prioritize_customer = 1");
      } else if (rawPrio === "false" || rawPrio === "0") {
        whereClauses.push("p.prioritize_customer = 0");
      }
    }

    const whereSql = whereClauses.length ? `WHERE ${whereClauses.join(" AND ")}` : "";
    const latestJoin = `
      FROM legacy_customers c
      LEFT JOIN (
        SELECT customer_id, MAX(id) AS latest_pred_id
        FROM legacy_predictions
        GROUP BY customer_id
      ) lp ON c.id = lp.customer_id
      LEFT JOIN legacy_predictions p ON p.id = lp.latest_pred_id
    `;

    const [[countRow]] = await pool.query(
      `SELECT COUNT(*) AS total ${latestJoin} ${whereSql}`,
      params
    );
    const total = Number(countRow.total);
    const totalPages = total > 0 ? Math.ceil(total / pageSizeParam) : 0;

    const [rows] = await pool.query(
      `SELECT
        c.id, c.age, c.job, c.marital, c.education,
        c.default_status, c.housing, c.loan, c.contact, c.month, c.day_of_week,
        c.pdays, c.previous, c.poutcome,
        c.emp_var_rate, c.cons_price_idx, c.cons_conf_idx, c.euribor3m, c.nr_employed,
        c.actual_subscribed, c.source, c.created_at,
        p.subscription_probability, p.prediction, p.prioritize_customer, p.threshold, p.predicted_at
      ${latestJoin}
      ${whereSql}
      ORDER BY c.id DESC
      LIMIT ? OFFSET ?`,
      [...params, pageSizeParam, offsetParam]
    );

    const items = rows.map((r) => ({
      id: r.id,
      age: r.age,
      job: r.job,
      marital: r.marital,
      education: r.education,
      default: r.default_status,
      housing: r.housing,
      loan: r.loan,
      contact: r.contact,
      month: r.month,
      day_of_week: r.day_of_week,
      pdays: r.pdays,
      previous: r.previous,
      poutcome: r.poutcome,
      emp_var_rate: r.emp_var_rate,
      cons_price_idx: r.cons_price_idx,
      cons_conf_idx: r.cons_conf_idx,
      euribor3m: r.euribor3m,
      nr_employed: r.nr_employed,
      actual_subscribed: r.actual_subscribed,
      source: r.source,
      created_at: r.created_at ? new Date(r.created_at).toISOString() : null,
      subscription_probability: r.subscription_probability,
      prediction: r.prediction,
      prioritize_customer:
        r.prioritize_customer !== null && r.prioritize_customer !== undefined
          ? Boolean(r.prioritize_customer)
          : null,
      threshold: r.threshold,
      predicted_at: r.predicted_at ? new Date(r.predicted_at).toISOString() : null,
    }));

    return res.json({
      db_connected: true,
      total,
      page: pageParam,
      page_size: pageSizeParam,
      total_pages: totalPages,
      items,
    });
  } catch (err) {
    console.warn("[WARN] Failed to query /customers from MySQL:", err.message);
    return res.json({
      db_connected: false,
      error: err.message,
      total: 0,
      page: pageParam,
      page_size: pageSizeParam,
      total_pages: 0,
      items: [],
    });
  }
});

// Aggregated Campaign Analytics endpoint for Tab 4 (Chart.js)
app.get("/api/analytics", async (req, res) => {
  const calendarMonths = [
    { key: "mar", label: "Mar" },
    { key: "apr", label: "Apr" },
    { key: "may", label: "May" },
    { key: "jun", label: "Jun" },
    { key: "jul", label: "Jul" },
    { key: "aug", label: "Aug" },
    { key: "sep", label: "Sep" },
    { key: "oct", label: "Oct" },
    { key: "nov", label: "Nov" },
    { key: "dec", label: "Dec" },
  ];
  const poutcomeOrder = [
    { key: "success", label: "Prior Success" },
    { key: "failure", label: "Prior Failure" },
    { key: "nonexistent", label: "No Prior History" },
  ];

  try {
    const thresholdVal = Number(THRESHOLD.toFixed(5));

    const [monthRows] = await pool.query(`
      SELECT
        LOWER(c.month) AS month_key,
        COUNT(*) AS total_contacts,
        SUM(CASE WHEN p.prioritize_customer = 1 THEN 1 ELSE 0 END) AS prioritized_count,
        SUM(CASE WHEN c.actual_subscribed = 'yes' THEN 1 ELSE 0 END) AS actual_yes_count,
        SUM(CASE WHEN c.actual_subscribed IS NOT NULL THEN 1 ELSE 0 END) AS actual_labeled_count
      FROM legacy_customers c
      INNER JOIN legacy_predictions p ON p.customer_id = c.id
      GROUP BY LOWER(c.month)
    `);

    const [poutRows] = await pool.query(`
      SELECT
        LOWER(c.poutcome) AS poutcome_key,
        COUNT(*) AS total_count,
        SUM(CASE WHEN p.prioritize_customer = 1 THEN 1 ELSE 0 END) AS prioritized_count,
        SUM(CASE WHEN c.actual_subscribed = 'yes' THEN 1 ELSE 0 END) AS actual_yes_count,
        SUM(CASE WHEN c.actual_subscribed IS NOT NULL THEN 1 ELSE 0 END) AS actual_labeled_count
      FROM legacy_customers c
      INNER JOIN legacy_predictions p ON p.customer_id = c.id
      GROUP BY LOWER(c.poutcome)
    `);

    const [bucketRows] = await pool.query(
      `
      SELECT
        LEAST(9, GREATEST(0, FLOOR(p.subscription_probability * 10))) AS bin_idx,
        COUNT(*) AS total_count,
        SUM(CASE WHEN p.subscription_probability >= ? THEN 1 ELSE 0 END) AS above_threshold_count
      FROM legacy_predictions p
      GROUP BY LEAST(9, GREATEST(0, FLOOR(p.subscription_probability * 10)))
      ORDER BY bin_idx ASC
      `,
      [thresholdVal]
    );

    const monthMap = new Map(monthRows.map((r) => [r.month_key, r]));
    const byMonth = calendarMonths.map(({ key, label }) => {
      const r = monthMap.get(key);
      const total = r ? Number(r.total_contacts) : 0;
      const prio = r ? Number(r.prioritized_count) : 0;
      const yesCnt = r ? Number(r.actual_yes_count) : 0;
      const labeledCnt = r ? Number(r.actual_labeled_count) : 0;
      return {
        month: key,
        label,
        total_contacts: total,
        prioritized_count: prio,
        prioritize_rate_pct: total > 0 ? Number(((prio / total) * 100).toFixed(2)) : 0,
        actual_yes_count: yesCnt,
        conversion_rate_pct: labeledCnt > 0 ? Number(((yesCnt / labeledCnt) * 100).toFixed(2)) : 0,
      };
    });

    const poutMap = new Map(poutRows.map((r) => [r.poutcome_key, r]));
    const byPoutcome = poutcomeOrder.map(({ key, label }) => {
      const r = poutMap.get(key);
      const count = r ? Number(r.total_count) : 0;
      const prio = r ? Number(r.prioritized_count) : 0;
      const yesCnt = r ? Number(r.actual_yes_count) : 0;
      const labeledCnt = r ? Number(r.actual_labeled_count) : 0;
      return {
        poutcome: key,
        label,
        count,
        prioritized_count: prio,
        prioritize_rate_pct: count > 0 ? Number(((prio / count) * 100).toFixed(2)) : 0,
        actual_yes_count: yesCnt,
        conversion_rate_pct: labeledCnt > 0 ? Number(((yesCnt / labeledCnt) * 100).toFixed(2)) : 0,
      };
    });

    const bucketMap = new Map(bucketRows.map((r) => [Number(r.bin_idx), r]));
    const probabilityBuckets = [];
    let totalRecords = 0;
    for (let i = 0; i < 10; i++) {
      const r = bucketMap.get(i);
      const count = r ? Number(r.total_count) : 0;
      const aboveCnt = r ? Number(r.above_threshold_count) : 0;
      const belowCnt = Math.max(0, count - aboveCnt);
      totalRecords += count;
      probabilityBuckets.push({
        bucket: `${i * 10}-${(i + 1) * 10}%`,
        bin_index: i,
        count,
        below_threshold_count: belowCnt,
        above_threshold_count: aboveCnt,
      });
    }

    return res.json({
      db_connected: true,
      total_records: totalRecords,
      threshold: thresholdVal,
      by_month: byMonth,
      by_poutcome: byPoutcome,
      probability_buckets: probabilityBuckets,
    });
  } catch (err) {
    console.warn("[WARN] Failed to query /api/analytics from MySQL:", err.message);
    return res.json({
      db_connected: false,
      error: err.message,
      total_records: 0,
      threshold: Number(THRESHOLD.toFixed(5)),
      by_month: [],
      by_poutcome: [],
      probability_buckets: [],
    });
  }
});

async function startServer() {
  ortSession = await ort.InferenceSession.create(MODEL_PATH, {
    executionProviders: ["cpu"],
  });
  console.log(`[INFO] Loaded ONNX model: ${MODEL_PATH} (threshold=${THRESHOLD})`);

  await initDb();

  const server = app.listen(PORT, HOST, () => {
    console.log(`[INFO] Node.js Express API listening on http://${HOST}:${PORT}`);
  });
  return server;
}

if (require.main === module) {
  startServer().catch((err) => {
    console.error("[FATAL] Failed to start server:", err);
    process.exit(1);
  });
}

module.exports = { app, startServer };
