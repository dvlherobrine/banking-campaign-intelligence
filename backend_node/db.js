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

    await pool.query(`
      CREATE TABLE IF NOT EXISTS customers (
        id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
        age INT NOT NULL,
        job VARCHAR(64) NOT NULL,
        marital VARCHAR(32) NOT NULL,
        education VARCHAR(64) NOT NULL,
        default_status VARCHAR(32) NOT NULL,
        housing VARCHAR(32) NOT NULL,
        loan VARCHAR(32) NOT NULL,
        contact VARCHAR(32) NOT NULL,
        month VARCHAR(16) NOT NULL,
        day_of_week VARCHAR(16) NOT NULL,
        pdays INT NOT NULL,
        previous INT NOT NULL,
        poutcome VARCHAR(32) NOT NULL,
        emp_var_rate DOUBLE NOT NULL,
        cons_price_idx DOUBLE NOT NULL,
        cons_conf_idx DOUBLE NOT NULL,
        euribor3m DOUBLE NOT NULL,
        nr_employed DOUBLE NOT NULL,
        actual_subscribed VARCHAR(16) NULL,
        source VARCHAR(32) NOT NULL,
        created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
        INDEX ix_customers_source (source),
        INDEX ix_customers_created_at (created_at)
      ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    `);

    await pool.query(`
      CREATE TABLE IF NOT EXISTS predictions (
        id INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
        customer_id INT NOT NULL,
        subscription_probability DOUBLE NOT NULL,
        prediction VARCHAR(8) NOT NULL,
        prioritize_customer BOOLEAN NOT NULL,
        threshold DOUBLE NOT NULL,
        predicted_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
        INDEX ix_predictions_customer_id (customer_id),
        INDEX ix_predictions_prioritize (prioritize_customer),
        INDEX ix_predictions_predicted_at (predicted_at),
        CONSTRAINT fk_predictions_customer
          FOREIGN KEY (customer_id) REFERENCES customers(id)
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
