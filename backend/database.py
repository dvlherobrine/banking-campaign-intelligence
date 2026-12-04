import logging
import os
import sys
from urllib.parse import quote_plus

from dotenv import load_dotenv
import pymysql
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

ENV_PATH = os.path.join(BASE_DIR, ".env")
load_dotenv(ENV_PATH)

MYSQL_HOST = os.getenv("MYSQL_HOST", "127.0.0.1")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "banking_campaign_db")

_encoded_user = quote_plus(MYSQL_USER)
_encoded_password = quote_plus(MYSQL_PASSWORD)

SQLALCHEMY_DATABASE_URL = (
    f"mysql+pymysql://{_encoded_user}:{_encoded_password}"
    f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4"
)

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=3600,
    connect_args={"connect_timeout": 3},
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def ensure_database_exists() -> None:
    """Create the target MySQL database if it does not already exist."""
    conn = pymysql.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        connect_timeout=3,
        charset="utf8mb4",
    )
    try:
        with conn.cursor() as cursor:
            safe_db = MYSQL_DATABASE.replace("`", "``")
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS `{safe_db}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
        conn.commit()
    finally:
        conn.close()


def init_db() -> bool:
    """Ensure the database exists and create ORM tables. Returns False if MySQL is unavailable."""
    try:
        ensure_database_exists()
        import backend.models_db  # noqa: F401 - register ORM models with Base.metadata

        Base.metadata.create_all(bind=engine)
        return True
    except Exception as exc:
        logger.warning("MySQL initialization skipped (database unavailable): %s", exc)
        return False


def get_db():
    """FastAPI dependency yielding a SQLAlchemy session (or None if creation fails)."""
    db = None
    try:
        db = SessionLocal()
        yield db
    finally:
        if db is not None:
            db.close()
