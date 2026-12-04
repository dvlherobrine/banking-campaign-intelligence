const path = require("path");
const mysql = require("mysql2/promise");
const dotenv = require("dotenv");

const BASE_DIR = path.resolve(__dirname, "..");
dotenv.config({ path: path.join(BASE_DIR, ".env") });

const DB_CONFIG = {
  host: process.env.MYSQL_HOST || "127.0.0.1",
  port: Number(process.env.MYSQL_PORT || 3306),
  user: process.env.MYSQL_USER || "root",
  password: process.env.MYSQL_PASSWORD || "",
  database: process.env.MYSQL_DATABASE || "banking_campaign_db",
};

const pool = mysql.createPool({
  host: DB_CONFIG.host,
  port: DB_CONFIG.port,
  user: DB_CONFIG.user,
  password: DB_CONFIG.password,
  database: DB_CONFIG.database,
  waitForConnections: true,
  connectionLimit: 10,
  queueLimit: 0,
  connectTimeout: 3000,
  timezone: "Z",
});

async function archiveLegacyFlatTablesIfPresent() {
  const [custTables] = await pool.query("SHOW TABLES LIKE 'customers'");
  if (!custTables.length) return;

  const [codeCols] = await pool.query("SHOW COLUMNS FROM customers LIKE 'customer_code'");
  if (codeCols.length > 0) {
    // Already using the normalized 3-table relational schema
    return;
  }

  // Archive legacy flat schema (customers + predictions) without losing existing data
  const [legacyPred] = await pool.query("SHOW TABLES LIKE 'legacy_predictions'");
  const [legacyCust] = await pool.query("SHOW TABLES LIKE 'legacy_customers'");
  const [predTables] = await pool.query("SHOW TABLES LIKE 'predictions'");

  if (predTables.length > 0 && legacyPred.length === 0) {
    await pool.query("RENAME TABLE predictions TO legacy_predictions");
    console.log("[INFO] Archived legacy flat table 'predictions' -> 'legacy_predictions'");
  } else if (predTables.length > 0) {
    await pool.query("DROP TABLE predictions");
  }

  if (legacyCust.length === 0) {
    await pool.query("RENAME TABLE customers TO legacy_customers");
    console.log("[INFO] Archived legacy flat table 'customers' -> 'legacy_customers'");
  } else {
    await pool.query("DROP TABLE customers");
  }
}

async function initDb() {
  let bootstrapConn = null;
  try {
    bootstrapConn = await mysql.createConnection({
      host: DB_CONFIG.host,
      port: DB_CONFIG.port,
      user: DB_CONFIG.user,
      password: DB_CONFIG.password,
      connectTimeout: 3000,
    });

    const safeDb = DB_CONFIG.database.replace(/`/g, "``");
    await bootstrapConn.query(
      `CREATE DATABASE IF NOT EXISTS \`${safeDb}\` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci`
    );
    await bootstrapConn.end();
    bootstrapConn = null;

    await archiveLegacyFlatTablesIfPresent();

    // 1. customers (master customer demographics & banking profile)
    await pool.query(`
      CREATE TABLE IF NOT EXISTS customers (
        id INT AUTO_INCREMENT PRIMARY KEY,
        customer_code VARCHAR(20) UNIQUE NOT NULL,
        full_name VARCHAR(100) NOT NULL,
        age INT NOT NULL,
        job VARCHAR(50) NOT NULL,
        marital VARCHAR(30) NOT NULL,
        education VARCHAR(50) NOT NULL,
        default_status VARCHAR(20) NOT NULL,
        housing VARCHAR(20) NOT NULL,
        loan VARCHAR(20) NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        INDEX ix_customers_code (customer_code),
        INDEX ix_customers_created_at (created_at)
      ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    `);

    // 2. campaign_samples (dated interactions & macroeconomic snapshots per customer)
    await pool.query(`
      CREATE TABLE IF NOT EXISTS campaign_samples (
        id INT AUTO_INCREMENT PRIMARY KEY,
        customer_id INT NOT NULL,
        sample_date DATETIME NOT NULL,
        contact VARCHAR(30) NOT NULL,
        month VARCHAR(15) NOT NULL,
        day_of_week VARCHAR(15) NOT NULL,
        pdays INT NOT NULL,
        previously_contacted TINYINT(1) NOT NULL,
        previous INT NOT NULL,
        poutcome VARCHAR(30) NOT NULL,
        emp_var_rate FLOAT NOT NULL,
        cons_price_idx FLOAT NOT NULL,
        cons_conf_idx FLOAT NOT NULL,
        euribor3m FLOAT NOT NULL,
        nr_employed FLOAT NOT NULL,
        notes VARCHAR(255) NULL,
        INDEX ix_samples_customer_date (customer_id, sample_date),
        CONSTRAINT fk_samples_customer
          FOREIGN KEY (customer_id) REFERENCES customers(id)
          ON DELETE CASCADE
      ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    `);

    // 3. predictions (ONNX scoring results tied to each campaign_sample)
    await pool.query(`
      CREATE TABLE IF NOT EXISTS predictions (
        id INT AUTO_INCREMENT PRIMARY KEY,
        sample_id INT NOT NULL,
        subscription_probability FLOAT NOT NULL,
        prediction VARCHAR(50) NOT NULL,
        prioritize_customer TINYINT(1) NOT NULL,
        threshold FLOAT NOT NULL,
        analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        INDEX ix_predictions_sample_id (sample_id),
        INDEX ix_predictions_prioritize (prioritize_customer),
        CONSTRAINT fk_predictions_sample
          FOREIGN KEY (sample_id) REFERENCES campaign_samples(id)
          ON DELETE CASCADE
      ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    `);

    // 4. Flat prediction log tables used by original /predict, /predict/bulk, /db/stats, and /customers endpoints
    await pool.query(`
      CREATE TABLE IF NOT EXISTS legacy_customers (
        id INT AUTO_INCREMENT PRIMARY KEY,
        age INT NOT NULL,
        job VARCHAR(50) NOT NULL,
        marital VARCHAR(30) NOT NULL,
        education VARCHAR(50) NOT NULL,
        default_status VARCHAR(20) NOT NULL,
        housing VARCHAR(20) NOT NULL,
        loan VARCHAR(20) NOT NULL,
        contact VARCHAR(30) NOT NULL,
        month VARCHAR(15) NOT NULL,
        day_of_week VARCHAR(15) NOT NULL,
        pdays INT NOT NULL,
        previous INT NOT NULL,
        poutcome VARCHAR(30) NOT NULL,
        emp_var_rate FLOAT NOT NULL,
        cons_price_idx FLOAT NOT NULL,
        cons_conf_idx FLOAT NOT NULL,
        euribor3m FLOAT NOT NULL,
        nr_employed FLOAT NOT NULL,
        actual_subscribed VARCHAR(10) NULL,
        source VARCHAR(30) NOT NULL DEFAULT 'single_ui',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        INDEX ix_legacy_customers_source (source),
        INDEX ix_legacy_customers_created_at (created_at)
      ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    `);

    await pool.query(`
      CREATE TABLE IF NOT EXISTS legacy_predictions (
        id INT AUTO_INCREMENT PRIMARY KEY,
        customer_id INT NOT NULL,
        subscription_probability FLOAT NOT NULL,
        prediction VARCHAR(50) NOT NULL,
        prioritize_customer TINYINT(1) NOT NULL,
        threshold FLOAT NOT NULL,
        predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        INDEX ix_legacy_predictions_customer_id (customer_id),
        INDEX ix_legacy_predictions_prioritize (prioritize_customer),
        CONSTRAINT fk_legacy_predictions_customer
          FOREIGN KEY (customer_id) REFERENCES legacy_customers(id)
          ON DELETE CASCADE
      ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    `);

    return true;
  } catch (err) {
    console.warn("[WARN] MySQL initialization skipped (database unavailable):", err.message);
    if (bootstrapConn) {
      try {
        await bootstrapConn.end();
      } catch (_) {}
    }
    return false;
  }
}

module.exports = {
  pool,
  initDb,
  DB_CONFIG,
};
