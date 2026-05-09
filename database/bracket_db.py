# database/bracket_db.py
"""Bracket order persistence layer.

A bracket order is the operator's ATOMIC entry+SL+TP intent. Internally
OpenAlgo splits it into three broker orders linked by `bracket_id`:

    parent_orderid  → entry leg (BUY or SELL)
    stoploss_orderid → SL-M child, only submitted after parent FILLED
    target_orderid  → LIMIT child, only submitted after parent FILLED

Lifecycle (managed by services/bracket_order_service.py):

    NEW → PARENT_PLACED → PARENT_FILLED → CHILDREN_PLACED → ONE_FILLED
        → COMPLETE   (other child cancelled via OCO)
        → FAILED     (parent rejection / placement error / orphan SL/TP)
        → CANCELLED  (operator cancelled the bracket)

Why a separate table from `pending_orders`: pending_orders is for
human-approval workflows (Chartink/TradingView). Brackets are
broker-conditional state, not user-conditional. Different lifecycle,
different ownership.
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime

import pytz
from sqlalchemy import Column, DateTime, Float, Index, Integer, String, Text, create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import scoped_session, sessionmaker
from sqlalchemy.pool import NullPool
from sqlalchemy.sql import func

from utils.logging import get_logger

logger = get_logger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL")
if DATABASE_URL and "sqlite" in DATABASE_URL:
    engine = create_engine(
        DATABASE_URL, poolclass=NullPool, connect_args={"check_same_thread": False}
    )
else:
    engine = create_engine(DATABASE_URL, pool_size=50, max_overflow=100, pool_timeout=10)

db_session = scoped_session(sessionmaker(autocommit=False, autoflush=False, bind=engine))
Base = declarative_base()
Base.query = db_session.query_property()


# ---- enum-like status set --------------------------------------

# String constants instead of an Enum so the column stays portable
# across SQLite + Postgres (SQLAlchemy enums in SQLite use VARCHAR
# CHECK constraints which complicate ALTER TABLE migrations).
STATUS_NEW = "NEW"
STATUS_PARENT_PLACED = "PARENT_PLACED"
STATUS_PARENT_FILLED = "PARENT_FILLED"
STATUS_CHILDREN_PLACED = "CHILDREN_PLACED"
STATUS_ONE_FILLED = "ONE_FILLED"
STATUS_COMPLETE = "COMPLETE"
STATUS_FAILED = "FAILED"
STATUS_CANCELLED = "CANCELLED"

ALL_STATUSES = (
    STATUS_NEW,
    STATUS_PARENT_PLACED,
    STATUS_PARENT_FILLED,
    STATUS_CHILDREN_PLACED,
    STATUS_ONE_FILLED,
    STATUS_COMPLETE,
    STATUS_FAILED,
    STATUS_CANCELLED,
)


def get_ist_timestamp():
    try:
        ist_now = datetime.now(pytz.UTC).astimezone(pytz.timezone("Asia/Kolkata"))
        return ist_now.strftime("%Y-%m-%d %H:%M:%S IST")
    except Exception as e:
        logger.exception(f"Error getting IST timestamp: {e}")
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S IST")


# ---- model ------------------------------------------------------


class BracketOrder(Base):
    __tablename__ = "bracket_orders"

    id = Column(Integer, primary_key=True)
    bracket_id = Column(String(36), nullable=False, unique=True, index=True)
    user_id = Column(String(255), nullable=False, index=True)
    strategy = Column(String(255), nullable=False)

    # Entry leg fields (snapshot of submitted intent).
    exchange = Column(String(20), nullable=False)
    symbol = Column(String(50), nullable=False)
    action = Column(String(10), nullable=False)  # BUY / SELL
    quantity = Column(Integer, nullable=False)
    pricetype = Column(String(20), nullable=False)  # MARKET / LIMIT
    product = Column(String(20), nullable=False)  # MIS / NRML
    price = Column(Float, default=0.0)

    # Bracket-specific intent (in points).
    stoploss_points = Column(Float, nullable=False)
    target_points = Column(Float, nullable=False)
    trailing_stoploss_points = Column(Float, nullable=True)

    # Broker order ids — populated as the lifecycle progresses.
    parent_orderid = Column(String(64), nullable=True, index=True)
    stoploss_orderid = Column(String(64), nullable=True, index=True)
    target_orderid = Column(String(64), nullable=True, index=True)

    # Computed at parent-fill time.
    parent_fill_price = Column(Float, nullable=True)
    stoploss_price = Column(Float, nullable=True)
    target_price = Column(Float, nullable=True)

    # Outcome.
    filled_leg = Column(String(20), nullable=True)  # 'stoploss' | 'target' | None
    realized_pnl = Column(Float, nullable=True)  # populated at COMPLETE

    status = Column(String(32), nullable=False, default=STATUS_NEW, index=True)
    last_error = Column(Text, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        Index("ix_bracket_user_status", "user_id", "status"),
        Index("ix_bracket_parent_orderid", "parent_orderid"),
    )


# ---- DDL bootstrap ---------------------------------------------


def init_db():
    """Create the bracket_orders table if it doesn't exist.

    Safe to call repeatedly; SQLAlchemy's create_all is idempotent.
    Called once at app startup from db_init_helper.py.
    """
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("bracket_orders table ready")
    except Exception as e:
        logger.exception(f"Failed to create bracket_orders table: {e}")
        raise


# ---- accessors --------------------------------------------------


def create_bracket(
    *,
    user_id: str,
    strategy: str,
    exchange: str,
    symbol: str,
    action: str,
    quantity: int,
    pricetype: str,
    product: str,
    price: float,
    stoploss_points: float,
    target_points: float,
    trailing_stoploss_points: float | None = None,
) -> "BracketOrder":
    """Insert a new bracket in NEW status. Returns the persisted row."""
    row = BracketOrder(
        bracket_id=str(uuid.uuid4()),
        user_id=user_id,
        strategy=strategy,
        exchange=exchange,
        symbol=symbol,
        action=action.upper(),
        quantity=quantity,
        pricetype=pricetype,
        product=product,
        price=price,
        stoploss_points=stoploss_points,
        target_points=target_points,
        trailing_stoploss_points=trailing_stoploss_points,
        status=STATUS_NEW,
    )
    db_session.add(row)
    db_session.commit()
    return row


def get_bracket(bracket_id: str) -> "BracketOrder | None":
    return BracketOrder.query.filter_by(bracket_id=bracket_id).first()


def get_brackets_by_parent_orderid(parent_orderid: str) -> "list[BracketOrder]":
    return BracketOrder.query.filter_by(parent_orderid=parent_orderid).all()


def get_brackets_by_child_orderid(child_orderid: str) -> "list[BracketOrder]":
    """Return brackets where this orderid is either the SL or TP child.

    Used by the OCO trigger when the WS proxy emits a fill event — we
    need to find the bracket without knowing which child was filled.
    """
    return BracketOrder.query.filter(
        (BracketOrder.stoploss_orderid == child_orderid)
        | (BracketOrder.target_orderid == child_orderid)
    ).all()


def get_active_brackets_for_user(user_id: str) -> "list[BracketOrder]":
    """Active = anything not in a terminal state."""
    terminal = (STATUS_COMPLETE, STATUS_FAILED, STATUS_CANCELLED)
    return (
        BracketOrder.query.filter(BracketOrder.user_id == user_id)
        .filter(~BracketOrder.status.in_(terminal))
        .order_by(BracketOrder.created_at.desc())
        .all()
    )


def list_brackets(
    *,
    user_id: str,
    symbol: str | None = None,
    strategy: str | None = None,
    since: datetime | None = None,
    limit: int = 500,
) -> "list[BracketOrder]":
    """Filtered listing — supports the runner's restart-recovery flow.

    Args:
        user_id: required (always filter to the requesting user).
        symbol: optional symbol filter.
        strategy: optional strategy filter (matches the ``strategy`` column).
        since: optional created_at lower bound (e.g. today's IST midnight
            for "this session" filtering).
        limit: hard cap so the endpoint can't be used to dump the
            full table.
    """
    q = BracketOrder.query.filter(BracketOrder.user_id == user_id)
    if symbol:
        q = q.filter(BracketOrder.symbol == symbol)
    if strategy:
        q = q.filter(BracketOrder.strategy == strategy)
    if since is not None:
        q = q.filter(BracketOrder.created_at >= since)
    return q.order_by(BracketOrder.created_at.desc()).limit(limit).all()


def update_bracket(bracket_id: str, **fields) -> "BracketOrder | None":
    """Patch arbitrary fields on a bracket row. Returns updated row or
    None if not found. Common usage:

        update_bracket(bid, status=STATUS_PARENT_FILLED,
                       parent_fill_price=320.5,
                       stoploss_price=315.5, target_price=335.5)
    """
    row = get_bracket(bracket_id)
    if row is None:
        return None
    for k, v in fields.items():
        if hasattr(row, k):
            setattr(row, k, v)
    db_session.commit()
    return row


def mark_failed(bracket_id: str, error: str) -> "BracketOrder | None":
    return update_bracket(bracket_id, status=STATUS_FAILED, last_error=error)


def mark_cancelled(bracket_id: str) -> "BracketOrder | None":
    return update_bracket(bracket_id, status=STATUS_CANCELLED)


__all__ = [
    "BracketOrder",
    "ALL_STATUSES",
    "STATUS_NEW",
    "STATUS_PARENT_PLACED",
    "STATUS_PARENT_FILLED",
    "STATUS_CHILDREN_PLACED",
    "STATUS_ONE_FILLED",
    "STATUS_COMPLETE",
    "STATUS_FAILED",
    "STATUS_CANCELLED",
    "init_db",
    "create_bracket",
    "get_bracket",
    "get_brackets_by_parent_orderid",
    "get_brackets_by_child_orderid",
    "get_active_brackets_for_user",
    "list_brackets",
    "update_bracket",
    "mark_failed",
    "mark_cancelled",
]
