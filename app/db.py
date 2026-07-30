"""
PostgreSQL logging for the Sentiment Analysis API.

Every prediction gets logged here: input text, which model served it,
the result, and confidence. This is the foundation for basic production
monitoring — e.g. tracking whether confidence is drifting down over time,
or whether the label distribution is shifting (see sql/queries.sql).

Design choice: logging is deliberately best-effort. If the database is
down or unreachable, log_prediction() catches the error, prints a warning,
and returns — it never raises. A logging outage should not take down the
prediction endpoint; that's a real production consideration, not an
oversight.
"""

import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/sentiment_api"
)

Base = declarative_base()

_engine = None
_SessionLocal = None


class PredictionLog(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True)
    text = Column(Text, nullable=False)
    model = Column(String(20), nullable=False)
    label = Column(String(10), nullable=False)
    confidence = Column(Float, nullable=False)
    probabilities = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


def _get_session_factory():
    """Lazily create the engine + session factory, and ensure the table exists."""
    global _engine, _SessionLocal
    if _SessionLocal is None:
        _engine = create_engine(DATABASE_URL, pool_pre_ping=True)
        Base.metadata.create_all(_engine)
        _SessionLocal = sessionmaker(bind=_engine)
    return _SessionLocal


def log_prediction(text: str, model: str, label: str, confidence: float, probabilities: dict) -> None:
    """
    Log a single prediction. Best-effort: any failure (DB down, table
    locked, network issue) is caught and printed as a warning rather than
    propagated, so a logging problem never breaks a prediction response.
    """
    try:
        SessionLocal = _get_session_factory()
        session = SessionLocal()
        try:
            session.add(PredictionLog(
                text=text, model=model, label=label,
                confidence=confidence, probabilities=probabilities,
            ))
            session.commit()
        finally:
            session.close()
    except Exception as e:  # noqa: BLE001 — intentional: any DB failure must not break predictions
        print(f"[db] Failed to log prediction (continuing anyway): {e}")
