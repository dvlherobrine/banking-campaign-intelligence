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
        `INSERT INTO customers (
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
        `INSERT INTO predictions (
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
        `INSERT INTO customers (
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
        `INSERT INTO predictions (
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
    const [[custCount]] = await pool.query("SELECT COUNT(*) AS cnt FROM customers");
    const [[predCount]] = await pool.query("SELECT COUNT(*) AS cnt FROM predictions");
    const [[highCount]] = await pool.query(
      "SELECT COUNT(*) AS cnt FROM predictions WHERE prioritize_customer = 1"
    );
    const [srcRows] = await pool.query(
      "SELECT source, COUNT(*) AS cnt FROM customers GROUP BY source"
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
      FROM customers c
      LEFT JOIN (
        SELECT customer_id, MAX(id) AS latest_pred_id
        FROM predictions
        GROUP BY customer_id
      ) lp ON c.id = lp.customer_id
      LEFT JOIN predictions p ON p.id = lp.latest_pred_id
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
