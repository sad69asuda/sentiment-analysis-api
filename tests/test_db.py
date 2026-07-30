"""
Tests for app/db.py.

Skipped automatically if Postgres isn't reachable — logging is meant to
degrade gracefully in production, and these tests reflect that: no DB
running means no DB tests, not a broken test suite.
"""

import pytest
from sqlalchemy import create_engine

from app.db import DATABASE_URL, PredictionLog, _get_session_factory, log_prediction


def _db_reachable() -> bool:
    """
    Best-effort reachability check used only to decide whether to skip
    DB-dependent tests — this must never raise, or it would crash test
    collection entirely rather than skipping gracefully. connect_timeout
    is a psycopg2-specific option, so it's only passed for postgres URLs;
    any other failure (wrong dialect, driver missing, connection refused,
    auth failure, etc.) is caught broadly and just means "skip".
    """
    try:
        connect_args = {"connect_timeout": 2} if DATABASE_URL.startswith("postgresql") else {}
        engine = create_engine(DATABASE_URL, connect_args=connect_args)
        with engine.connect():
            return True
    except Exception:  # noqa: BLE001 — deliberately broad; see docstring
        return False


skip_if_no_db = pytest.mark.skipif(
    not _db_reachable(),
    reason="Postgres not reachable at DATABASE_URL — run `docker compose up -d db` first",
)


@skip_if_no_db
def test_log_prediction_inserts_row():
    SessionLocal = _get_session_factory()
    session = SessionLocal()
    before_count = session.query(PredictionLog).count()
    session.close()

    log_prediction(
        text="test row from pytest",
        model="bertweet",
        label="positive",
        confidence=0.99,
        probabilities={"negative": 0.005, "neutral": 0.005, "positive": 0.99},
    )

    session = SessionLocal()
    after_count = session.query(PredictionLog).count()
    session.close()

    assert after_count == before_count + 1


@skip_if_no_db
def test_log_prediction_never_raises_on_bad_data():
    """Even with slightly odd input, logging should not raise — it's best-effort."""
    log_prediction(
        text="",  # edge case: empty text (API itself blocks this, but db layer shouldn't crash)
        model="bertweet",
        label="neutral",
        confidence=0.5,
        probabilities={"negative": 0.25, "neutral": 0.5, "positive": 0.25},
    )
