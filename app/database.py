import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

# SQLite database file located in the project root
DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "crisismind.db"))
SQLALCHEMY_DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

def run_migrations():
    """Ensures existing SQLite database schema stays up-to-date with new model fields."""
    if os.path.exists(DB_PATH):
        try:
            import sqlite3
            conn = sqlite3.connect(DB_PATH)
            cur = conn.cursor()
            
            # 1. rescue_resources table migration
            cur.execute("PRAGMA table_info(rescue_resources);")
            res_cols = [row[1] for row in cur.fetchall()]
            if res_cols and "compatible_disaster_types" not in res_cols:
                cur.execute("ALTER TABLE rescue_resources ADD COLUMN compatible_disaster_types VARCHAR(255);")
                conn.commit()

            # 2. emergency_reports table migration for incident_id
            cur.execute("PRAGMA table_info(emergency_reports);")
            rep_cols = [row[1] for row in cur.fetchall()]
            if rep_cols and "incident_id" not in rep_cols:
                cur.execute("ALTER TABLE emergency_reports ADD COLUMN incident_id VARCHAR(30);")
                cur.execute("UPDATE emergency_reports SET incident_id = 'INC' || substr('00000' || id, -5, 5) WHERE incident_id IS NULL;")
                conn.commit()
            elif rep_cols and "incident_id" in rep_cols:
                # Backfill any null incident_id values
                cur.execute("UPDATE emergency_reports SET incident_id = 'INC' || substr('00000' || id, -5, 5) WHERE incident_id IS NULL OR incident_id = '';")
                conn.commit()

            conn.close()
        except Exception as e:
            print(f"[DB Migration]: {e}")

run_migrations()

def get_db():
    """FastAPI dependency for yielding database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
