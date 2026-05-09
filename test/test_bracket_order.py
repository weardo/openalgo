"""Bracket-order state-machine tests.

These tests stub the three broker-facing service functions
(`place_order`, `get_order_status`, `cancel_order`) so the bracket
service can be driven deterministically without a running broker or
sandbox price feed.

Why we stub them via `sys.modules` instead of importing first
-------------------------------------------------------------
The OpenAlgo codebase has a circular import cycle between
`services.place_order_service` and `restx_api/__init__.py` that only
resolves cleanly when `app.py` is imported (it sequences the loads in
the right order). For unit tests we don't want to bring up the full
Flask app, so we install lightweight stub modules in `sys.modules` for
the three downstream services BEFORE the bracket service is imported.
The bracket service does its imports lazily inside functions, so it
will pick up these stubs at call time.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import types

import pytest

# --- stub the downstream services BEFORE anything else --------------
#
# The bracket service does `from services.place_order_service import
# place_order` (and the same for orderstatus and cancel) lazily inside
# its functions. By placing stub modules in sys.modules now, those
# lazy imports resolve to our stubs rather than triggering the
# restx_api ↔ services circular cycle.
#
# Import the REAL `services` package first so Python sets up __path__
# correctly (the package itself has no problematic imports). Only
# override the leaf modules whose imports trigger the cycle.
import services  # noqa: E402

_place_mod = types.ModuleType("services.place_order_service")
_status_mod = types.ModuleType("services.orderstatus_service")
_cancel_mod = types.ModuleType("services.cancel_order_service")


def _default_place_order(order_data, api_key=None, **kw):
    raise NotImplementedError("test must monkeypatch services.place_order_service.place_order")


def _default_get_order_status(status_data, api_key=None, **kw):
    raise NotImplementedError("test must monkeypatch services.orderstatus_service.get_order_status")


def _default_cancel_order(orderid, api_key=None, **kw):
    raise NotImplementedError("test must monkeypatch services.cancel_order_service.cancel_order")


_place_mod.place_order = _default_place_order
_status_mod.get_order_status = _default_get_order_status
_cancel_mod.cancel_order = _default_cancel_order

sys.modules["services.place_order_service"] = _place_mod
sys.modules["services.orderstatus_service"] = _status_mod
sys.modules["services.cancel_order_service"] = _cancel_mod

# Per-process DB. File-based so the watcher thread (different SQLAlchemy
# connection) sees rows the main thread committed.
_TMP_DB = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_TMP_DB.close()
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB.name}"

# --- now safe to import database + bracket service -------------------
from database import bracket_db  # noqa: E402
from services import bracket_order_service as svc  # noqa: E402

# Stub the auth-db verify_api_key as well (importing auth_db is heavy).
_auth_mod = sys.modules.setdefault("database.auth_db", types.ModuleType("database.auth_db"))


def _fake_verify_api_key(key):
    return "user-123" if key == "TESTKEY" else None


_auth_mod.verify_api_key = _fake_verify_api_key


@pytest.fixture(autouse=True)
def _setup_db():
    bracket_db.init_db()
    yield
    bracket_db.BracketOrder.query.delete()
    bracket_db.db_session.commit()


@pytest.fixture(autouse=True)
def _fast_polling(monkeypatch):
    monkeypatch.setattr(svc, "_POLL_INTERVAL_S", 0.01)


def _wait_until(predicate, timeout=2.0, interval=0.02):
    """Poll predicate(). Each iteration we expire the SQLAlchemy session
    so the main thread sees writes the watcher thread committed —
    without expire_all the identity map serves stale rows forever.
    """
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        bracket_db.db_session.expire_all()
        if predicate():
            return True
        time.sleep(interval)
    return False


# --- happy path: BUY parent, target hits ----------------------------


def test_buy_target_hit_completes_with_positive_pnl(monkeypatch):
    placed: list[dict] = []
    cancelled: list[str] = []
    fill_state = {"parent": "open", "tp": "open", "sl": "open"}

    def fake_place(order_data, api_key=None, **kw):
        placed.append(order_data)
        return True, {"orderid": f"OID{len(placed)}", "status": "success"}, 200

    def fake_status(status_data, api_key=None, **kw):
        oid = status_data["orderid"]
        if oid == "OID1":
            return True, {"data": {"order_status": fill_state["parent"], "average_price": 100.0}}, 200
        if oid == "OID2":  # SL leg
            return True, {"data": {"order_status": fill_state["sl"], "average_price": 95.0}}, 200
        if oid == "OID3":  # TP leg
            return True, {"data": {"order_status": fill_state["tp"], "average_price": 110.0}}, 200
        return False, {}, 404

    def fake_cancel(orderid, api_key=None, **kw):
        cancelled.append(orderid)
        return True, {"status": "success"}, 200

    monkeypatch.setattr(svc, "_PARENT_TIMEOUT_S", 5)
    monkeypatch.setattr(svc, "_CHILD_TIMEOUT_S", 5)
    monkeypatch.setattr(_place_mod, "place_order", fake_place)
    monkeypatch.setattr(_status_mod, "get_order_status", fake_status)
    monkeypatch.setattr(_cancel_mod, "cancel_order", fake_cancel)

    payload = {
        "apikey": "TESTKEY", "strategy": "test_buy_tp", "exchange": "NSE",
        "symbol": "RELIANCE", "action": "BUY", "quantity": 10,
        "pricetype": "MARKET", "product": "MIS", "price": 0.0,
        "stoploss_points": 5.0, "target_points": 10.0,
    }
    ok, resp, http = svc.submit_bracket(payload, api_key="TESTKEY")
    assert ok and http == 200, resp
    bracket_id = resp["bracket_id"]

    fill_state["parent"] = "complete"
    assert _wait_until(
        lambda: bracket_db.get_bracket(bracket_id).status == bracket_db.STATUS_CHILDREN_PLACED
    ), f"children never placed; status={bracket_db.get_bracket(bracket_id).status}"

    bracket = bracket_db.get_bracket(bracket_id)
    assert bracket.parent_fill_price == 100.0
    assert bracket.stoploss_price == 95.0
    assert bracket.target_price == 110.0
    assert len(placed) == 3

    fill_state["tp"] = "complete"
    assert _wait_until(
        lambda: bracket_db.get_bracket(bracket_id).status == bracket_db.STATUS_COMPLETE
    ), f"OCO never settled; status={bracket_db.get_bracket(bracket_id).status}"

    bracket = bracket_db.get_bracket(bracket_id)
    assert bracket.filled_leg == "target"
    assert bracket.realized_pnl == pytest.approx(100.0)  # +10 pts × 10 qty
    assert "OID2" in cancelled


# --- SELL parent, SL hits → negative PnL ----------------------------


def test_sell_stoploss_hit_completes_with_negative_pnl(monkeypatch):
    placed: list[dict] = []
    cancelled: list[str] = []
    fill_state = {"parent": "open", "tp": "open", "sl": "open"}

    def fake_place(order_data, api_key=None, **kw):
        placed.append(order_data)
        return True, {"orderid": f"OID{len(placed)}"}, 200

    def fake_status(status_data, **kw):
        oid = status_data["orderid"]
        if oid == "OID1":
            return True, {"data": {"order_status": fill_state["parent"], "average_price": 200.0}}, 200
        if oid == "OID2":
            return True, {"data": {"order_status": fill_state["sl"], "average_price": 207.0}}, 200
        if oid == "OID3":
            return True, {"data": {"order_status": fill_state["tp"], "average_price": 185.0}}, 200
        return False, {}, 404

    def fake_cancel(orderid, **kw):
        cancelled.append(orderid)
        return True, {"status": "success"}, 200

    monkeypatch.setattr(svc, "_PARENT_TIMEOUT_S", 5)
    monkeypatch.setattr(svc, "_CHILD_TIMEOUT_S", 5)
    monkeypatch.setattr(_place_mod, "place_order", fake_place)
    monkeypatch.setattr(_status_mod, "get_order_status", fake_status)
    monkeypatch.setattr(_cancel_mod, "cancel_order", fake_cancel)

    payload = {
        "apikey": "TESTKEY", "strategy": "test_sell_sl", "exchange": "NSE",
        "symbol": "INFY", "action": "SELL", "quantity": 5,
        "pricetype": "MARKET", "product": "MIS", "price": 0.0,
        "stoploss_points": 7.0, "target_points": 15.0,
    }
    ok, resp, _ = svc.submit_bracket(payload, api_key="TESTKEY")
    assert ok
    bracket_id = resp["bracket_id"]

    fill_state["parent"] = "complete"
    assert _wait_until(
        lambda: bracket_db.get_bracket(bracket_id).status == bracket_db.STATUS_CHILDREN_PLACED
    )
    bracket = bracket_db.get_bracket(bracket_id)
    assert bracket.stoploss_price == 207.0
    assert bracket.target_price == 185.0

    fill_state["sl"] = "complete"
    assert _wait_until(
        lambda: bracket_db.get_bracket(bracket_id).status == bracket_db.STATUS_COMPLETE
    )
    bracket = bracket_db.get_bracket(bracket_id)
    assert bracket.filled_leg == "stoploss"
    # SELL exit @ 207 vs entry 200 = SL hit (loss of 7×5 = 35).
    assert bracket.realized_pnl == pytest.approx(-35.0)
    assert "OID3" in cancelled


# --- parent rejection short-circuits --------------------------------


def test_parent_rejection_marks_failed_no_children(monkeypatch):
    placed: list[dict] = []

    def fake_place(order_data, **kw):
        placed.append(order_data)
        return False, {"status": "error", "message": "insufficient margin"}, 400

    monkeypatch.setattr(_place_mod, "place_order", fake_place)

    payload = {
        "apikey": "TESTKEY", "strategy": "test_reject", "exchange": "NSE",
        "symbol": "RELIANCE", "action": "BUY", "quantity": 10,
        "pricetype": "MARKET", "product": "MIS", "price": 0.0,
        "stoploss_points": 5.0, "target_points": 10.0,
    }
    ok, resp, http = svc.submit_bracket(payload, api_key="TESTKEY")
    assert not ok
    assert http == 400
    assert "insufficient margin" in resp["message"]
    bracket = bracket_db.get_bracket(resp["bracket_id"])
    assert bracket.status == bracket_db.STATUS_FAILED
    assert len(placed) == 1


# --- child placement failure → cancel partial leg, mark FAILED ------


def test_child_placement_failure_cancels_other_and_marks_failed(monkeypatch):
    placed: list[dict] = []
    cancelled: list[str] = []
    fill_state = {"parent": "open"}
    place_responses = [
        (True, {"orderid": "OID1"}, 200),
        (True, {"orderid": "OID2"}, 200),
        (False, {"orderid": "OID3", "message": "TP rejected"}, 400),
    ]

    def fake_place(order_data, **kw):
        placed.append(order_data)
        return place_responses[len(placed) - 1]

    def fake_status(status_data, **kw):
        if status_data["orderid"] == "OID1":
            return True, {"data": {"order_status": fill_state["parent"], "average_price": 100.0}}, 200
        return True, {"data": {"order_status": "open"}}, 200

    def fake_cancel(orderid, **kw):
        cancelled.append(orderid)
        return True, {}, 200

    monkeypatch.setattr(svc, "_PARENT_TIMEOUT_S", 5)
    monkeypatch.setattr(_place_mod, "place_order", fake_place)
    monkeypatch.setattr(_status_mod, "get_order_status", fake_status)
    monkeypatch.setattr(_cancel_mod, "cancel_order", fake_cancel)

    payload = {
        "apikey": "TESTKEY", "strategy": "test_child_fail", "exchange": "NSE",
        "symbol": "TCS", "action": "BUY", "quantity": 10,
        "pricetype": "MARKET", "product": "MIS", "price": 0.0,
        "stoploss_points": 5.0, "target_points": 10.0,
    }
    ok, resp, _ = svc.submit_bracket(payload, api_key="TESTKEY")
    assert ok
    bracket_id = resp["bracket_id"]

    fill_state["parent"] = "complete"
    assert _wait_until(
        lambda: bracket_db.get_bracket(bracket_id).status == bracket_db.STATUS_FAILED
    )
    bracket = bracket_db.get_bracket(bracket_id)
    assert "manual reconcile" in (bracket.last_error or "")
    assert "OID2" in cancelled


# --- cancel API in PARENT_PLACED state ------------------------------


def test_cancel_in_parent_placed_state(monkeypatch):
    cancelled: list[str] = []

    def fake_place(order_data, **kw):
        return True, {"orderid": "OID1"}, 200

    def fake_status(status_data, **kw):
        return True, {"data": {"order_status": "open"}}, 200

    def fake_cancel(orderid, **kw):
        cancelled.append(orderid)
        return True, {}, 200

    monkeypatch.setattr(svc, "_PARENT_TIMEOUT_S", 60)
    monkeypatch.setattr(_place_mod, "place_order", fake_place)
    monkeypatch.setattr(_status_mod, "get_order_status", fake_status)
    monkeypatch.setattr(_cancel_mod, "cancel_order", fake_cancel)

    payload = {
        "apikey": "TESTKEY", "strategy": "x", "exchange": "NSE", "symbol": "RELIANCE",
        "action": "BUY", "quantity": 10, "pricetype": "MARKET", "product": "MIS",
        "price": 0.0, "stoploss_points": 5.0, "target_points": 10.0,
    }
    ok, resp, _ = svc.submit_bracket(payload, api_key="TESTKEY")
    bracket_id = resp["bracket_id"]

    cok, cresp, chttp = svc.cancel_bracket(bracket_id, api_key="TESTKEY")
    assert cok
    assert chttp == 200
    assert "OID1" in cancelled
    assert bracket_db.get_bracket(bracket_id).status == "CANCELLED"
    # Parent never filled → no open position → no warning needed.
    assert cresp.get("warning") is None


def test_cancel_after_children_placed_includes_open_position_warning(monkeypatch):
    """Regression: pre-cancel status must be snapshotted before update_bracket
    mutates the identity-mapped row, otherwise the warning never fires."""
    fill_state = {"parent": "open"}

    def fake_place(order_data, **kw):
        return True, {"orderid": f"OID{int(time.monotonic_ns())%1000}"}, 200

    def fake_status(status_data, **kw):
        oid = status_data["orderid"]
        if "1" in oid[-1:]:  # crude — different orderids per place
            pass
        return True, {"data": {"order_status": fill_state["parent"], "average_price": 100.0}}, 200

    def fake_cancel(orderid, **kw):
        return True, {}, 200

    # Sequence parent → children → keep children open → cancel.
    placed_oids: list[str] = []

    def seq_place(order_data, **kw):
        oid = f"OID{len(placed_oids) + 1}"
        placed_oids.append(oid)
        return True, {"orderid": oid}, 200

    def seq_status(status_data, **kw):
        oid = status_data["orderid"]
        if oid == "OID1":
            return True, {"data": {"order_status": fill_state["parent"], "average_price": 100.0}}, 200
        return True, {"data": {"order_status": "open"}}, 200

    monkeypatch.setattr(svc, "_PARENT_TIMEOUT_S", 5)
    monkeypatch.setattr(svc, "_CHILD_TIMEOUT_S", 5)
    monkeypatch.setattr(_place_mod, "place_order", seq_place)
    monkeypatch.setattr(_status_mod, "get_order_status", seq_status)
    monkeypatch.setattr(_cancel_mod, "cancel_order", fake_cancel)

    payload = {
        "apikey": "TESTKEY", "strategy": "x", "exchange": "NSE", "symbol": "RELIANCE",
        "action": "BUY", "quantity": 10, "pricetype": "MARKET", "product": "MIS",
        "price": 0.0, "stoploss_points": 5.0, "target_points": 10.0,
    }
    ok, resp, _ = svc.submit_bracket(payload, api_key="TESTKEY")
    bracket_id = resp["bracket_id"]

    fill_state["parent"] = "complete"
    assert _wait_until(
        lambda: bracket_db.get_bracket(bracket_id).status == bracket_db.STATUS_CHILDREN_PLACED
    )

    cok, cresp, chttp = svc.cancel_bracket(bracket_id, api_key="TESTKEY")
    assert cok
    assert chttp == 200
    # Parent had filled → position is OPEN → warning MUST fire.
    assert cresp.get("warning") is not None
    assert "OPEN" in cresp["warning"]
    assert bracket_db.get_bracket(bracket_id).status == "CANCELLED"
