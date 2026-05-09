"""REST endpoint for bracket orders.

Four operations under one namespace:

    POST   /placebracketorder/         → submit_bracket
    GET    /placebracketorder/         → list brackets (filterable)
    GET    /placebracketorder/<id>     → bracket status
    DELETE /placebracketorder/<id>     → cancel_bracket

The endpoint is intentionally thin — all state-machine logic lives in
services/bracket_order_service.py. This mirrors the place_order pattern
but adds GET/DELETE because brackets are stateful objects (unlike a
single order which the broker tracks).
"""
import datetime as dt
import os

from flask import jsonify, make_response, request
from flask_restx import Namespace, Resource
from marshmallow import ValidationError

from database.auth_db import verify_api_key
from database.bracket_db import get_bracket, list_brackets
from limiter import limiter
from restx_api.schemas import BracketOrderSchema
from services.bracket_order_service import cancel_bracket, submit_bracket
from utils.logging import get_logger

ORDER_RATE_LIMIT = os.getenv("ORDER_RATE_LIMIT", "10 per second")
api = Namespace("place_bracket_order", description="Bracket Order API (emulated)")

logger = get_logger(__name__)
bracket_schema = BracketOrderSchema()


@api.route("/", strict_slashes=False)
class PlaceBracketOrder(Resource):
    @limiter.limit(ORDER_RATE_LIMIT)
    def post(self):
        """Submit a bracket order — entry + SL + TP atomically."""
        try:
            data = request.json
            try:
                bracket_data = bracket_schema.load(data)
            except ValidationError as err:
                return make_response(
                    jsonify({"status": "error", "message": str(err.messages)}), 400
                )

            api_key = bracket_data.get("apikey")
            success, response_data, status_code = submit_bracket(
                payload=bracket_data, api_key=api_key
            )
            return make_response(jsonify(response_data), status_code)
        except Exception:
            logger.exception("Unexpected error in PlaceBracketOrder endpoint.")
            return make_response(
                jsonify(
                    {
                        "status": "error",
                        "message": "An unexpected error occurred in the API endpoint",
                    }
                ),
                500,
            )

    @limiter.limit(ORDER_RATE_LIMIT)
    def get(self):
        """List brackets for the authenticated user, with optional filters.

        Query params (all optional except apikey):
          apikey    — required
          symbol    — filter to one symbol
          strategy  — filter to one strategy label
          since     — ISO date (YYYY-MM-DD); brackets created at or after
                      this date are returned. Use to scope to "today"
                      for restart recovery.
          limit     — max rows (server caps at 500)

        Returns ``data`` as a list of bracket dicts (same fields as the
        single-bracket GET).
        """
        api_key = request.args.get("apikey")
        if not api_key:
            return make_response(
                jsonify({"status": "error", "message": "apikey required"}), 400
            )
        user_id = verify_api_key(api_key)
        if not user_id:
            return make_response(
                jsonify({"status": "error", "message": "Invalid openalgo apikey"}), 403
            )

        symbol = request.args.get("symbol")
        strategy = request.args.get("strategy")
        since_str = request.args.get("since")
        try:
            limit = min(int(request.args.get("limit", "500")), 500)
        except ValueError:
            limit = 500

        since = None
        if since_str:
            try:
                # Treat as IST midnight; use naive datetime since
                # bracket created_at is server-local.
                since = dt.datetime.fromisoformat(since_str)
            except ValueError:
                return make_response(
                    jsonify({
                        "status": "error",
                        "message": "since must be ISO date/datetime (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS)",
                    }),
                    400,
                )

        rows = list_brackets(
            user_id=user_id, symbol=symbol, strategy=strategy,
            since=since, limit=limit,
        )
        return make_response(
            jsonify(
                {
                    "status": "success",
                    "count": len(rows),
                    "data": [
                        {
                            "bracket_id": r.bracket_id,
                            "symbol": r.symbol,
                            "exchange": r.exchange,
                            "strategy": r.strategy,
                            "action": r.action,
                            "quantity": r.quantity,
                            "stoploss_points": r.stoploss_points,
                            "target_points": r.target_points,
                            "parent_orderid": r.parent_orderid,
                            "stoploss_orderid": r.stoploss_orderid,
                            "target_orderid": r.target_orderid,
                            "parent_fill_price": r.parent_fill_price,
                            "stoploss_price": r.stoploss_price,
                            "target_price": r.target_price,
                            "filled_leg": r.filled_leg,
                            "realized_pnl": r.realized_pnl,
                            "bracket_status": r.status,
                            "last_error": r.last_error,
                            "created_at": r.created_at.isoformat() if r.created_at else None,
                        }
                        for r in rows
                    ],
                }
            ),
            200,
        )


@api.route("/<string:bracket_id>", strict_slashes=False)
class BracketOrderById(Resource):
    @limiter.limit(ORDER_RATE_LIMIT)
    def get(self, bracket_id: str):
        """Inspect bracket state. Useful for clients polling completion."""
        api_key = (request.json or {}).get("apikey") if request.is_json else request.args.get("apikey")
        if not api_key:
            return make_response(
                jsonify({"status": "error", "message": "apikey required"}), 400
            )
        from database.auth_db import verify_api_key

        if not verify_api_key(api_key):
            return make_response(
                jsonify({"status": "error", "message": "Invalid openalgo apikey"}), 403
            )

        bracket = get_bracket(bracket_id)
        if bracket is None:
            return make_response(
                jsonify({"status": "error", "message": "bracket not found"}), 404
            )
        return make_response(
            jsonify(
                {
                    "status": "success",
                    "data": {
                        "bracket_id": bracket.bracket_id,
                        "symbol": bracket.symbol,
                        "exchange": bracket.exchange,
                        "action": bracket.action,
                        "quantity": bracket.quantity,
                        "stoploss_points": bracket.stoploss_points,
                        "target_points": bracket.target_points,
                        "parent_orderid": bracket.parent_orderid,
                        "stoploss_orderid": bracket.stoploss_orderid,
                        "target_orderid": bracket.target_orderid,
                        "parent_fill_price": bracket.parent_fill_price,
                        "stoploss_price": bracket.stoploss_price,
                        "target_price": bracket.target_price,
                        "filled_leg": bracket.filled_leg,
                        "realized_pnl": bracket.realized_pnl,
                        "bracket_status": bracket.status,
                        "last_error": bracket.last_error,
                    },
                }
            ),
            200,
        )

    @limiter.limit(ORDER_RATE_LIMIT)
    def delete(self, bracket_id: str):
        """Cancel an in-flight bracket. See bracket_order_service.cancel_bracket."""
        api_key = (request.json or {}).get("apikey") if request.is_json else request.args.get("apikey")
        if not api_key:
            return make_response(
                jsonify({"status": "error", "message": "apikey required"}), 400
            )
        from database.auth_db import verify_api_key

        if not verify_api_key(api_key):
            return make_response(
                jsonify({"status": "error", "message": "Invalid openalgo apikey"}), 403
            )

        success, response_data, status_code = cancel_bracket(
            bracket_id=bracket_id, api_key=api_key
        )
        return make_response(jsonify(response_data), status_code)
