/**
 * Seed 25 named customers (CUST-1001 to CUST-1025) with multi-sample time-series
 * interactions derived from dataset/bank-additional-full.csv, and run ONNX inference
 * on 20 customers while leaving 5 customers' latest samples un-analyzed.
 *
 * Usage:
 *   node backend_node/seed_relational.js
 *   node backend_node/seed_relational.js --reset
 */

const fs = require("fs");
const path = require("path");
const { parse } = require("csv-parse/sync");
const ort = require("onnxruntime-node");
const { pool, initDb } = require("./db");

const BASE_DIR = path.resolve(__dirname, "..");
const DATASET_PATH = path.join(BASE_DIR, "dataset", "bank-additional-full.csv");
const MODEL_PATH = path.join(BASE_DIR, "models", "banking_campaign_model.onnx");
const META_PATH = path.join(BASE_DIR, "models", "model_metadata.json");

const NAMED_CUSTOMERS = [
  "Shamirpet Branch - Rajesh Sharma",
  "Banjara Hills - Ananya Rao",
  "Jubilee Hills - Vikram Reddy",
  "Madhapur Tech Hub - Priya Nair",
  "Secunderabad Main - Arjun Deshmukh",
  "Gachibowli Branch - Sneha Kulkarni",
  "Kukatpally - Karthik Iyer",
  "Begumpet - Meera Krishnan",
  "Ameerpet - Rohan Verma",
  "Kondapur - Divya Menon",
  "Hitech City - Siddharth Joshi",
  "Somajiguda - Kavya Subramanian",
  "Dilsukhnagar - Aditya Patel",
  "Miyapur - Neha Choudhary",
  "Himayatnagar - Pranav Kapoor",
  "Manikonda - Shreya Banerjee",
  "LB Nagar - Nikhil Agarwal",
  "Uppal Branch - Pooja Sengupta",
  "Kompally - Varun Malhotra",
  "Tarnaka - Ishita Mukherjee",
  "Nallagandla - Deepika Hegde",
  "Financial District - Tarun Bhatia",
  "Sainikpuri - Lakshmi Narayanan",
  "Alwal Branch - Manish Tiwari",
  "Attapur - Swati Gokhale",
];

// Macro regimes grounded in UCI Bank Marketing clusters (ordered chronologically)
const MACRO_PROGRESSION = [
  {
    sample_date: "2025-05-14 10:30:00",
    month: "may",
    day_of_week: "wed",
    emp_var_rate: 1.4,
    cons_price_idx: 94.465,
    cons_conf_idx: -41.8,
    euribor3m: 4.962,
    nr_employed: 5228.1,
    contact: "telephone",
    pdays: 999,
    previous: 0,
    poutcome: "nonexistent",
    notes: "Initial cold outreach during high-rate cycle; customer requested follow-up later.",
  },
  {
    sample_date: "2025-11-19 14:15:00",
    month: "nov",
    day_of_week: "wed",
    emp_var_rate: -0.1,
    cons_price_idx: 93.2,
    cons_conf_idx: -42.0,
    euribor3m: 4.12,
    nr_employed: 5195.8,
    contact: "cellular",
    pdays: 999,
    previous: 1,
    poutcome: "failure",
    notes: "Mid-year follow-up call; comparing competing fixed-deposit rates.",
  },
  {
    sample_date: "2026-03-11 11:00:00",
    month: "mar",
    day_of_week: "wed",
    emp_var_rate: -1.8,
    cons_price_idx: 92.893,
    cons_conf_idx: -46.2,
    euribor3m: 1.299,
    nr_employed: 5099.1,
    contact: "cellular",
    pdays: 14,
    previous: 1,
    poutcome: "failure",
    notes: "Rate-cut check-in; engaged on 12-month promotional term deposit offer.",
  },
  {
    sample_date: "2026-06-18 15:45:00",
    month: "jun",
    day_of_week: "thu",
    emp_var_rate: -2.9,
    cons_price_idx: 92.963,
    cons_conf_idx: -40.8,
    euribor3m: 1.266,
    nr_employed: 5076.2,
    contact: "cellular",
    pdays: 5,
    previous: 2,
    poutcome: "success",
    notes: "Warm callback after prior term maturity; strong conversion readiness.",
  },
  {
    sample_date: "2026-10-22 16:20:00",
    month: "oct",
    day_of_week: "thu",
    emp_var_rate: -1.1,
    cons_price_idx: 94.601,
    cons_conf_idx: -49.5,
    euribor3m: 0.959,
    nr_employed: 4963.6,
    contact: "cellular",
    pdays: 3,
    previous: 3,
    poutcome: "success",
    notes: "Q4 wealth-review outreach; high-priority renewal discussion.",
  },
];

function normalizeCat(val) {
  return String(val == null ? "" : val).trim().toLowerCase();
}

function pickDiverseSourceRows(records, count) {
  // Separate high-likelihood ('yes') and standard ('no') profiles to get realistic variety
  const yesRows = records.filter((r) => normalizeCat(r.y) === "yes");
  const noRows = records.filter((r) => normalizeCat(r.y) === "no");

  const picked = [];
  const stepYes = Math.max(1, Math.floor(yesRows.length / 12));
  const stepNo = Math.max(1, Math.floor(noRows.length / 15));

  for (let i = 0; i < count; i++) {
    if (i % 2 === 0 && Math.floor(i / 2) * stepYes < yesRows.length) {
      picked.push(yesRows[Math.floor(i / 2) * stepYes]);
    } else {
      const idx = Math.min(i * stepNo, noRows.length - 1);
      picked.push(noRows[idx]);
    }
  }
  return picked;
}

async function runOnnxBatch(ortSession, metadata, sampleInputs) {
  const featureNames = metadata.feature_names;
  const catSet = new Set(metadata.categorical_features);
  const onnxInputMap = metadata.onnx_input_map || {};
  const probsOutName = (metadata.onnx_output_names && metadata.onnx_output_names[1]) || "probabilities";

  const n = sampleInputs.length;
  const feeds = {};

  for (const feat of featureNames) {
    const tensorName = onnxInputMap[feat] || feat;
    if (catSet.has(feat)) {
      feeds[tensorName] = new ort.Tensor(
        "string",
        sampleInputs.map((r) => String(r[feat])),
        [n, 1]
      );
    } else {
      const arr = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        arr[i] = Number(sampleInputs[i][feat]);
      }
      feeds[tensorName] = new ort.Tensor("float32", arr, [n, 1]);
    }
  }

  const out = await ortSession.run(feeds);
  const probsTensor = out[probsOutName] || out[Object.keys(out)[1]];
  const probs = new Array(n);
  for (let i = 0; i < n; i++) {
    probs[i] = Number(probsTensor.data[i * 2 + 1]);
  }
  return probs;
}

async function seedRelational({ reset = false } = {}) {
  const dbReady = await initDb();
  if (!dbReady) {
    console.error("[ERROR] Could not connect to MySQL. Ensure MySQL80 is running and .env is configured.");
    return 1;
  }

  const [[existing]] = await pool.query("SELECT COUNT(*) AS cnt FROM customers");
  if (Number(existing.cnt) > 0 && !reset) {
    console.log(
      `[SKIP] customers table already has ${existing.cnt} rows. Pass --reset to re-seed.`
    );
    return 0;
  }

  if (!fs.existsSync(DATASET_PATH)) {
    console.error(`[ERROR] Dataset not found: ${DATASET_PATH}`);
    return 1;
  }

  const csvText = fs.readFileSync(DATASET_PATH, "utf-8").replace(/^\uFEFF/, "");
  const records = parse(csvText, {
    delimiter: ";",
    columns: (hdr) => hdr.map((h) => String(h).trim()),
    skip_empty_lines: true,
    trim: true,
  });

  const metadata = JSON.parse(fs.readFileSync(META_PATH, "utf-8"));
  const threshold = Number(metadata.threshold);
  const ortSession = await ort.InferenceSession.create(MODEL_PATH, {
    executionProviders: ["cpu"],
  });

  const sourceRows = pickDiverseSourceRows(records, NAMED_CUSTOMERS.length);
  const conn = await pool.getConnection();

  try {
    await conn.beginTransaction();

    if (reset) {
      await conn.query("DELETE FROM predictions");
      await conn.query("DELETE FROM campaign_samples");
      await conn.query("DELETE FROM customers");
      await conn.query("ALTER TABLE predictions AUTO_INCREMENT = 1");
      await conn.query("ALTER TABLE campaign_samples AUTO_INCREMENT = 1");
      await conn.query("ALTER TABLE customers AUTO_INCREMENT = 1");
      console.log("[RESET] Cleared customers, campaign_samples, and predictions.");
    }

    const toScore = []; // { sampleId, inferRow }
    let totalSamples = 0;

    for (let idx = 0; idx < NAMED_CUSTOMERS.length; idx++) {
      const src = sourceRows[idx];
      const customerCode = `CUST-${1001 + idx}`;
      const fullName = NAMED_CUSTOMERS[idx];

      const cust = {
        customer_code: customerCode,
        full_name: fullName,
        age: Math.trunc(Number(src.age)),
        job: normalizeCat(src.job),
        marital: normalizeCat(src.marital),
        education: normalizeCat(src.education),
        default_status: normalizeCat(src.default),
        housing: normalizeCat(src.housing),
        loan: normalizeCat(src.loan),
      };

      const [custRes] = await conn.query(
        `INSERT INTO customers (
          customer_code, full_name, age, job, marital, education, default_status, housing, loan
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
        [
          cust.customer_code,
          cust.full_name,
          cust.age,
          cust.job,
          cust.marital,
          cust.education,
          cust.default_status,
          cust.housing,
          cust.loan,
        ]
      );
      const customerId = custRes.insertId;

      // Customers 0..11 (12 customers): 3 to 5 dated samples showing time-series progression
      // Customers 12..19 (8 customers): 2 dated samples each
      // Customers 20..24 (5 customers): 1-3 samples with their LATEST sample left un-analyzed
      let sampleCount;
      if (idx < 4) sampleCount = 5;
      else if (idx < 8) sampleCount = 4;
      else if (idx < 12) sampleCount = 3;
      else if (idx < 20) sampleCount = 2;
      else sampleCount = idx < 22 ? 3 : 1;

      // Choose chronological slice from MACRO_PROGRESSION (ending with latest for rich profiles)
      const startOffset = MACRO_PROGRESSION.length - sampleCount;
      const isPendingCustomer = idx >= 20; // Last 5 customers have un-analyzed latest sample

      for (let s = 0; s < sampleCount; s++) {
        const isLastSample = s === sampleCount - 1;
        let step;

        if (isLastSample && idx % 2 === 1) {
          // Use exact historical macro/contact attributes from the CSV row on latest sample
          const rawPdays = Math.trunc(Number(src.pdays));
          step = {
            sample_date: "2026-11-12 10:00:00",
            contact: normalizeCat(src.contact),
            month: normalizeCat(src.month),
            day_of_week: normalizeCat(src.day_of_week),
            pdays: rawPdays,
            previously_contacted: rawPdays !== 999 ? 1 : 0,
            previous: Math.trunc(Number(src.previous)),
            poutcome: normalizeCat(src.poutcome),
            emp_var_rate: Number(src["emp.var.rate"]),
            cons_price_idx: Number(src["cons.price.idx"]),
            cons_conf_idx: Number(src["cons.conf.idx"]),
            euribor3m: Number(src.euribor3m),
            nr_employed: Number(src["nr.employed"]),
            notes: `Latest campaign snapshot imported from UCI profile (historical outcome: ${normalizeCat(src.y)}).`,
          };
        } else {
          const tpl = MACRO_PROGRESSION[startOffset + s];
          step = {
            ...tpl,
            previously_contacted: tpl.pdays !== 999 ? 1 : 0,
          };
        }

        const [sampleRes] = await conn.query(
          `INSERT INTO campaign_samples (
            customer_id, sample_date, contact, month, day_of_week,
            pdays, previously_contacted, previous, poutcome,
            emp_var_rate, cons_price_idx, cons_conf_idx, euribor3m, nr_employed, notes
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
          [
            customerId,
            step.sample_date,
            step.contact,
            step.month,
            step.day_of_week,
            step.pdays,
            step.previously_contacted,
            step.previous,
            step.poutcome,
            step.emp_var_rate,
            step.cons_price_idx,
            step.cons_conf_idx,
            step.euribor3m,
            step.nr_employed,
            step.notes,
          ]
        );
        const sampleId = sampleRes.insertId;
        totalSamples += 1;

        // Leave the latest sample un-analyzed for the last 5 customers (CUST-1021..CUST-1025)
        if (isPendingCustomer && isLastSample) {
          continue;
        }

        toScore.push({
          sampleId,
          inferRow: {
            age: cust.age,
            job: cust.job,
            marital: cust.marital,
            education: cust.education,
            default: cust.default_status,
            housing: cust.housing,
            loan: cust.loan,
            contact: step.contact,
            month: step.month,
            day_of_week: step.day_of_week,
            pdays: step.pdays === 999 ? 0 : step.pdays,
            previous: step.previous,
            poutcome: step.poutcome,
            "emp.var.rate": step.emp_var_rate,
            "cons.price.idx": step.cons_price_idx,
            "cons.conf.idx": step.cons_conf_idx,
            euribor3m: step.euribor3m,
            "nr.employed": step.nr_employed,
            previously_contacted: step.previously_contacted,
          },
        });
      }
    }

    const probs = await runOnnxBatch(
      ortSession,
      metadata,
      toScore.map((item) => item.inferRow)
    );

    const predRows = toScore.map((item, i) => {
      const prob = probs[i];
      const isHigh = prob >= threshold;
      return [
        item.sampleId,
        Number(prob.toFixed(4)),
        isHigh ? "Yes" : "No",
        isHigh ? 1 : 0,
        Number(threshold.toFixed(5)),
      ];
    });

    await conn.query(
      `INSERT INTO predictions (
        sample_id, subscription_probability, prediction, prioritize_customer, threshold
      ) VALUES ?`,
      [predRows]
    );

    await conn.commit();
    console.log(
      `[SUCCESS] Seeded ${NAMED_CUSTOMERS.length} customers, ${totalSamples} campaign_samples, and ${predRows.length} predictions (5 customers' latest samples intentionally left un-analyzed).`
    );
    return 0;
  } catch (err) {
    await conn.rollback();
    console.error("[ERROR] Relational seeding failed:", err);
    return 1;
  } finally {
    conn.release();
  }
}

if (require.main === module) {
  const reset = process.argv.includes("--reset");
  seedRelational({ reset })
    .then(async (code) => {
      await pool.end();
      process.exit(code);
    })
    .catch(async (err) => {
      console.error(err);
      await pool.end();
      process.exit(1);
    });
}

module.exports = { seedRelational };
