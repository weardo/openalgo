# services/bracket_order_service.py
"""Bracket order orchestration — emulates broker-side BO at the OpenAlgo layer.

Most Indian retail brokers (notably Zerodha since 2020) deprecated native
bracket orders. OpenAlgo restores the abstraction by composing three plain
orders linked by a `bracket_id`:

    parent          (entry, BUY/SELL, MIS or NRML)
    stoploss        (SL-M, opposite action, only after parent FILLED)
    target          (LIMIT, opposite action, only after parent FILLED)

Lifecycle:

    NEW
      └── submit_bracket() places the parent
            ↓
    PARENT_PLACED
      └── _watch_parent_fill() polls orderstatus until terminal
            ├── 'rejected'     → FAILED (last_error set)
            └── 'complete'     → compute SL/TP from fill_price ± points,
                                 place both children
                                  ↓
    CHILDREN_PLACED
      └── _watch_children_oco() polls both children until either fills
            ├── one fills      → cancel the other → COMPLETE
            └── both rejected  → FAILED (orphaned position!)

Failure semantics
-----------------
If the parent rejects, no child is placed → no position to clean up.
If a child placement fails after parent fill, the bracket goes FAILED but
the position is OPEN — the operator must square off manually. This is
documented in the API response and surfaced via `last_error`.

Process restart resilience is v2 work. v1 caveat: if the openalgo process
restarts mid-bracket, the watcher dies and the children may not be placed
or OCO'd. The DB row remains for forensic inspection. The pending_orders
crash-recovery shutdown helper is the right pattern to copy when adding
this; for v1 we expect operators to manually reconcile.
"""
from __future__ import annotations

import threading
import time
from typing import Any

from database.bracket_db import (
    STATUS_CHILDREN_PLACED,
    STATUS_COMPLETE,
    STATUS_FAILED,
    STATUS_ONE_FILLED,
    STATUS_PARENT_FILLED,
    STATUS_PARENT_PLACED,
    create_bracket,
    db_session,
    get_bracket,
    mark_failed,
    update_bracket,
)
from utils.logging import get_logger

logger = get_logger(__name__)

# Polling cadence. Tuned for reasonable freshness vs. broker rate limits;
# Zerodha's orderbook endpoint allows ~3 req/s per user — 2s gives us
# headroom to poll multiple brackets concurrently.
_POLL_INTERVAL_S = 2.0
_PARENT_TIMEOUT_S = 60 * 60  # 1h: market orders fill in seconds, but
                              # LIMIT entries may sit; rejection
                              # surfaces fast via 'rejected' status.
_CHILD_TIMEOUT_S = 60 * 60 * 8  # 8h: covers a full intraday session.


# ---- public API -------------------------------------------------


def submit_bracket(
    payload: dict[str, Any],
    api_key: str,
) -> tuple[bool, dict[str, Any], int]:
    """Place a bracket order.

    Args:
        payload: Validated bracket payload (post BracketOrderSchema.load).
        api_key: OpenAlgo API key (used for child placements + cancels).

    Returns:
        (success, response_dict, http_status). On success:
            response = {
                "status": "success",
                "bracket_id": <uuid>,
                "parent_orderid": <broker order id>,
                "bracket_status": "PARENT_PLACED",
            }
    """
    from database.auth_db import verify_api_key
    from services.place_order_service import place_order

    user_id = verify_api_key(api_key)
    if not user_id:
        return False, {"status": "error", "message": "Invalid openalgo apikey"}, 403

    # Persist intent first so the bracket survives a parent-place crash.
    bracket = create_bracket(
        user_id=user_id,
        strategy=payload["strategy"],
        exchange=payload["exchange"],
        symbol=payload["symbol"],
        action=payload["action"].upper(),
        quantity=int(payload["quantity"]),
        pricetype=payload.get("pricetype", "MARKET"),
        product=payload.get("product", "MIS"),
        price=float(payload.get("price", 0.0) or 0.0),
        stoploss_points=float(payload["stoploss_points"]),
        target_points=float(payload["target_points"]),
        trailing_stoploss_points=payload.get("trailing_stoploss_points"),
    )
    bracket_id = bracket.bracket_id
    logger.info(
        f"[Bracket] {bracket_id} created for {bracket.symbol} "
        f"{bracket.action} qty={bracket.quantity} SL={bracket.stoploss_points} "
        f"TP={bracket.target_points}"
    )

    parent_order = {
        "apikey": api_key,
        "strategy": bracket.strategy,
        "exchange": bracket.exchange,
        "symbol": bracket.symbol,
        "action": bracket.action,
        "quantity": str(bracket.quantity),
        "pricetype": bracket.pricetype,
        "product": bracket.product,
        "price": str(bracket.price),
        "trigger_price": "0",
        "disclosed_quantity": "0",
    }
    success, response, http = place_order(parent_order, api_key=api_key)
    if not success:
        err = response.get("message", "parent order placement failed")
        mark_failed(bracket_id, err)
        return False, {
            "status": "error",
            "bracket_id": bracket_id,
            "message": f"parent order rejected: {err}",
        }, http

    parent_orderid = str(response.get("orderid"))
    update_bracket(
        bracket_id,
        parent_orderid=parent_orderid,
        status=STATUS_PARENT_PLACED,
    )
    logger.info(f"[Bracket] {bracket_id} parent placed orderid={parent_orderid}")

    # Spawn watcher. Daemon=True so a process exit doesn't block on it.
    thread = threading.Thread(
        target=_watch_parent_fill,
        args=(bracket_id, api_key),
        name=f"bracket-parent-{bracket_id[:8]}",
        daemon=True,
    )
    thread.start()

    return True, {
        "status": "success",
        "bracket_id": bracket_id,
        "parent_orderid": parent_orderid,
        "bracket_status": STATUS_PARENT_PLACED,
        "message": "bracket submitted; SL/TP children will arm on parent fill",
    }, 200


def cancel_bracket(
    bracket_id: str,
    api_key: str,
) -> tuple[bool, dict[str, Any], int]:
    """Cancel an in-flight bracket.

    Behavior depends on current state:
      PARENT_PLACED    → cancel parent, mark CANCELLED.
      PARENT_FILLED    → racy; treat like CHILDREN_PLACED if children
                         have orderids, else mark CANCELLED with
                         operator warning (position still open!).
      CHILDREN_PLACED  → cancel both children, mark CANCELLED. Operator
                         is responsible for closing the position.
      Terminal states  → 409.
    """
    from services.cancel_order_service import cancel_order

    bracket = get_bracket(bracket_id)
    if bracket is None:
        return False, {"status": "error", "message": "bracket not found"}, 404
    if bracket.status in (STATUS_COMPLETE, STATUS_FAILED, "CANCELLED"):
        return False, {
            "status": "error",
            "message": f"bracket already in terminal state {bracket.status}",
        }, 409

    # Snapshot the pre-cancel status — update_bracket() below mutates
    # the same identity-mapped object, so bracket.status would otherwise
    # read "CANCELLED" by the time we compute the warning.
    pre_status = bracket.status

    cancellations: list[str] = []
    if pre_status == STATUS_PARENT_PLACED and bracket.parent_orderid:
        cancel_order(bracket.parent_orderid, api_key=api_key)
        cancellations.append(bracket.parent_orderid)
    elif pre_status in (STATUS_CHILDREN_PLACED, STATUS_ONE_FILLED):
        for oid in (bracket.stoploss_orderid, bracket.target_orderid):
            if oid:
                cancel_order(oid, api_key=api_key)
                cancellations.append(oid)

    update_bracket(bracket_id, status="CANCELLED")
    return True, {
        "status": "success",
        "bracket_id": bracket_id,
        "cancelled_orderids": cancellations,
        "warning": (
            "if parent had filled, the entry position remains OPEN — "
            "square off manually if needed"
        ) if pre_status in (STATUS_PARENT_FILLED, STATUS_CHILDREN_PLACED, STATUS_ONE_FILLED) else None,
    }, 200


# ---- watchers ---------------------------------------------------


def _watch_parent_fill(bracket_id: str, api_key: str) -> None:
    """Background loop: poll parent until terminal.

    On 'complete' → place SL/TP children, transition to CHILDREN_PLACED,
    and hand off to _watch_children_oco. On 'rejected' → mark FAILED.
    On timeout → mark FAILED (orphan-safe: no children placed yet).
    """
    from services.orderstatus_service import get_order_status
    from services.place_order_service import place_order

    deadline = time.monotonic() + _PARENT_TIMEOUT_S
    bracket = get_bracket(bracket_id)
    if bracket is None or not bracket.parent_orderid:
        logger.error(f"[Bracket] {bracket_id} parent watcher started without parent_orderid")
        return

    try:
        while time.monotonic() < deadline:
            time.sleep(_POLL_INTERVAL_S)
            success, resp, _ = get_order_status(
                {"orderid": bracket.parent_orderid, "strategy": bracket.strategy},
                api_key=api_key,
            )
            if not success:
                # Transient — keep polling. orderstatus also returns
                # 'order not found' shortly after placement; tolerate.
                continue
            data = resp.get("data", {})
            broker_status = (data.get("order_status") or "").lower()
            if broker_status == "complete":
                fill_price = float(data.get("average_price") or 0.0)
                if fill_price <= 0:
                    fill_price = float(data.get("price") or 0.0)
                if fill_price <= 0:
                    mark_failed(bracket_id, "parent filled but no price reported")
                    return
                _arm_children(bracket_id, api_key, fill_price, place_order)
                return
            if broker_status == "rejected":
                mark_failed(bracket_id, f"parent rejected: {data.get('rejection_reason', '')}")
                return
            if broker_status == "cancelled":
                update_bracket(bracket_id, status="CANCELLED")
                return
            # 'open', 'trigger pending', 'modified' — keep polling.
        mark_failed(bracket_id, f"parent fill timeout after {_PARENT_TIMEOUT_S}s")
    except Exception as exc:
        logger.exception(f"[Bracket] {bracket_id} parent watcher crashed: {exc}")
        mark_failed(bracket_id, f"watcher crash: {exc}")
    finally:
        db_session.remove()


def _arm_children(
    bracket_id: str,
    api_key: str,
    fill_price: float,
    place_order_fn,
) -> None:
    """Compute child price levels from parent fill, place both children,
    then start the OCO watcher."""
    bracket = get_bracket(bracket_id)
    if bracket is None:
        return

    # BUY parent → SELL children below(SL) / above(TP).
    # SELL parent → BUY children above(SL) / below(TP).
    parent_buy = bracket.action == "BUY"
    sl_price = fill_price - bracket.stoploss_points if parent_buy else fill_price + bracket.stoploss_points
    tp_price = fill_price + bracket.target_points if parent_buy else fill_price - bracket.target_points
    child_action = "SELL" if parent_buy else "BUY"

    update_bracket(
        bracket_id,
        status=STATUS_PARENT_FILLED,
        parent_fill_price=fill_price,
        stoploss_price=round(sl_price, 2),
        target_price=round(tp_price, 2),
    )
    logger.info(
        f"[Bracket] {bracket_id} parent FILLED @ {fill_price} → "
        f"SL {sl_price:.2f}, TP {tp_price:.2f}"
    )

    sl_payload = {
        "apikey": api_key,
        "strategy": bracket.strategy,
        "exchange": bracket.exchange,
        "symbol": bracket.symbol,
        "action": child_action,
        "quantity": str(bracket.quantity),
        "pricetype": "SL-M",
        "product": bracket.product,
        "price": "0",
        "trigger_price": str(round(sl_price, 2)),
        "disclosed_quantity": "0",
    }
    tp_payload = {
        "apikey": api_key,
        "strategy": bracket.strategy,
        "exchange": bracket.exchange,
        "symbol": bracket.symbol,
        "action": child_action,
        "quantity": str(bracket.quantity),
        "pricetype": "LIMIT",
        "product": bracket.product,
        "price": str(round(tp_price, 2)),
        "trigger_price": "0",
        "disclosed_quantity": "0",
    }

    sl_ok, sl_resp, _ = place_order_fn(sl_payload, api_key=api_key)
    tp_ok, tp_resp, _ = place_order_fn(tp_payload, api_key=api_key)
    if not (sl_ok and tp_ok):
        # One placement failed → cancel the other to avoid an unsymmetric
        # bracket. Position stays open; operator must reconcile.
        from services.cancel_order_service import cancel_order
        if sl_ok:
            cancel_order(str(sl_resp.get("orderid")), api_key=api_key)
        if tp_ok:
            cancel_order(str(tp_resp.get("orderid")), api_key=api_key)
        mark_failed(
            bracket_id,
            f"child placement failed (sl_ok={sl_ok}, tp_ok={tp_ok}); "
            f"position OPEN — manual reconcile required",
        )
        return

    update_bracket(
        bracket_id,
        stoploss_orderid=str(sl_resp.get("orderid")),
        target_orderid=str(tp_resp.get("orderid")),
        status=STATUS_CHILDREN_PLACED,
    )
    logger.info(
        f"[Bracket] {bracket_id} children placed SL={sl_resp.get('orderid')} "
        f"TP={tp_resp.get('orderid')} → CHILDREN_PLACED"
    )

    threading.Thread(
        target=_watch_children_oco,
        args=(bracket_id, api_key),
        name=f"bracket-oco-{bracket_id[:8]}",
        daemon=True,
    ).start()


def _watch_children_oco(bracket_id: str, api_key: str) -> None:
    """OCO watcher: when either child fills, cancel the other."""
    from services.cancel_order_service import cancel_order
    from services.orderstatus_service import get_order_status

    deadline = time.monotonic() + _CHILD_TIMEOUT_S
    try:
        while time.monotonic() < deadline:
            time.sleep(_POLL_INTERVAL_S)
            bracket = get_bracket(bracket_id)
            if bracket is None or bracket.status != STATUS_CHILDREN_PLACED:
                return  # cancelled out from under us

            sl_data = _safe_status(get_order_status, bracket.stoploss_orderid, api_key, bracket.strategy)
            tp_data = _safe_status(get_order_status, bracket.target_orderid, api_key, bracket.strategy)
            sl_status = (sl_data.get("order_status") or "").lower()
            tp_status = (tp_data.get("order_status") or "").lower()

            sl_filled = sl_status == "complete"
            tp_filled = tp_status == "complete"
            if sl_filled and tp_filled:
                # Pathological — both filled before our cancel landed.
                _settle_complete(bracket_id, "both", sl_data, tp_data)
                return
            if sl_filled:
                update_bracket(bracket_id, status=STATUS_ONE_FILLED, filled_leg="stoploss")
                cancel_order(bracket.target_orderid, api_key=api_key)
                _settle_complete(bracket_id, "stoploss", sl_data, tp_data)
                return
            if tp_filled:
                update_bracket(bracket_id, status=STATUS_ONE_FILLED, filled_leg="target")
                cancel_order(bracket.stoploss_orderid, api_key=api_key)
                _settle_complete(bracket_id, "target", sl_data, tp_data)
                return
            # Both 'open'/'trigger pending'/etc. → keep polling.
        mark_failed(bracket_id, f"OCO watcher timeout after {_CHILD_TIMEOUT_S}s")
    except Exception as exc:
        logger.exception(f"[Bracket] {bracket_id} OCO watcher crashed: {exc}")
        mark_failed(bracket_id, f"OCO watcher crash: {exc}")
    finally:
        db_session.remove()


# ---- helpers ----------------------------------------------------


def _safe_status(get_fn, orderid: str | None, api_key: str, strategy: str) -> dict[str, Any]:
    if not orderid:
        return {}
    try:
        success, resp, _ = get_fn(
            {"orderid": orderid, "strategy": strategy},
            api_key=api_key,
        )
        return resp.get("data", {}) if success else {}
    except Exception:
        return {}


def _settle_complete(
    bracket_id: str,
    filled_leg: str,
    sl_data: dict[str, Any],
    tp_data: dict[str, Any],
) -> None:
    """Compute realized PnL and mark COMPLETE. PnL is signed: positive
    means the bracket made money, negative means it lost (typical for
    SL hit)."""
    bracket = get_bracket(bracket_id)
    if bracket is None:
        return
    if filled_leg == "target":
        exit_price = float(tp_data.get("average_price") or bracket.target_price or 0.0)
    elif filled_leg == "stoploss":
        exit_price = float(sl_data.get("average_price") or bracket.stoploss_price or 0.0)
    else:  # 'both' — pick whichever gives a meaningful price
        exit_price = float(
            tp_data.get("average_price") or sl_data.get("average_price") or 0.0
        )
    sign = 1.0 if bracket.action == "BUY" else -1.0
    pnl = sign * (exit_price - (bracket.parent_fill_price or 0.0)) * bracket.quantity
    update_bracket(
        bracket_id,
        status=STATUS_COMPLETE,
        filled_leg=filled_leg,
        realized_pnl=round(pnl, 2),
    )
    logger.info(
        f"[Bracket] {bracket_id} COMPLETE — {filled_leg} hit @ {exit_price}, "
        f"realized P&L {pnl:+.2f}"
    )
