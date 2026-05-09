"""REST endpoint for bracket orders.

Three operations under one namespace:

    POST   /placebracketorder/         → submit_bracket
    GET    /placebracketorder/<id>     → bracket status
    DELETE /placebracketorder/<id>     → cancel_bracket

The endpoint is intentionally thin — all state-machine logic lives in
services/bracket_order_service.py. This mirrors the place_order pattern
but adds GET/DELETE because brackets are stateful objects (unlike a
single order which the broker tracks).
"""
import os

from flask import jsonify, make_response, request
from flask_restx import Namespace, Resource
from marshmallow import ValidationError

from database.bracket_db import get_bracket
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
