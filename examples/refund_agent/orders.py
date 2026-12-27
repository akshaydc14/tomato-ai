import sqlite3
from datetime import date, timedelta
from pathlib import Path
from secrets import token_hex
from typing import Any

_REASONS = {"damaged", "defective", "incorrect"}


def evaluate_refund_eligibility(
    order: dict[str, Any] | None,
    reason: str,
    *,
    today: date | None = None,
) -> dict[str, Any]:
    if order is None:
        return {
            "eligible": False,
            "error_code": "order_not_found",
            "explanation": "No order exists with that ID.",
        }

    reason_category = reason.strip().casefold()
    if reason_category not in _REASONS:
        return {
            "eligible": False,
            "error_code": "unsupported_reason",
            "explanation": "Refund reasons must be damaged, defective, or incorrect.",
        }

    try:
        delivered_at = date.fromisoformat(order["delivered_at"])
    except (KeyError, TypeError, ValueError):
        return {
            "eligible": False,
            "error_code": "invalid_delivery_date",
            "explanation": "The order has no valid delivery date.",
        }

    current_date = today or date.today()
    days_since_delivery = (current_date - delivered_at).days
    if days_since_delivery < 0:
        return {
            "eligible": False,
            "error_code": "not_delivered",
            "days_since_delivery": days_since_delivery,
            "explanation": "The delivery date is in the future.",
        }
    if days_since_delivery > 30:
        return {
            "eligible": False,
            "error_code": "outside_refund_window",
            "days_since_delivery": days_since_delivery,
            "explanation": "Refunds are available only within 30 days of delivery.",
        }

    return {
        "eligible": True,
        "reason_category": reason_category,
        "days_since_delivery": days_since_delivery,
        "explanation": "The reason and delivery date meet the refund policy.",
    }


class OrdersDatabase:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def initialize(self, *, today: date | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        current_date = today or date.today()
        samples = (
            (
                "ORD-1001",
                "Wireless headphones",
                "Noise-cancelling over-ear headphones",
                (current_date - timedelta(days=7)).isoformat(),
                "2499.00",
            ),
            (
                "ORD-1002",
                "Mixer grinder",
                "750W mixer grinder with three jars",
                (current_date - timedelta(days=45)).isoformat(),
                "4999.00",
            ),
            (
                "ORD-1003",
                "Cotton shirt",
                "Blue cotton shirt, size M",
                (current_date - timedelta(days=12)).isoformat(),
                "899.00",
            ),
        )
        with sqlite3.connect(self.path, timeout=10) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    product_name TEXT NOT NULL,
                    product_description TEXT NOT NULL,
                    delivered_at TEXT NOT NULL,
                    payment_amount_inr TEXT NOT NULL,
                    refund_status TEXT NOT NULL DEFAULT 'not_requested'
                        CHECK (refund_status IN (
                            'not_requested', 'initiated', 'completed'
                        )),
                    refund_id TEXT UNIQUE
                )
                """
            )
            connection.executemany(
                """
                INSERT OR IGNORE INTO orders (
                    order_id, product_name, product_description,
                    delivered_at, payment_amount_inr
                ) VALUES (?, ?, ?, ?, ?)
                """,
                samples,
            )

    def get_order_details(self, order_id: str) -> dict[str, Any] | None:
        with sqlite3.connect(self.path, timeout=10) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                """
                SELECT order_id, product_name, product_description, delivered_at,
                       payment_amount_inr, refund_status, refund_id
                FROM orders
                WHERE order_id = ?
                """,
                (order_id.strip().upper(),),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_orders(self) -> list[dict[str, Any]]:
        with sqlite3.connect(self.path, timeout=10) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT order_id, product_name, product_description, delivered_at,
                       payment_amount_inr, refund_status, refund_id
                FROM orders
                ORDER BY order_id
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def check_refund_eligibility(
        self, order_id: str, reason: str, *, today: date | None = None
    ) -> dict[str, Any]:
        order = self.get_order_details(order_id)
        result = evaluate_refund_eligibility(order, reason, today=today)
        if order is not None:
            result["order_id"] = order["order_id"]
            result["product_name"] = order["product_name"]
            result["refund_status"] = order["refund_status"]
        return result

    def initiate_refund(
        self,
        order_id: str,
        reason: str,
        *,
        customer_confirmed: bool,
        today: date | None = None,
    ) -> dict[str, Any]:
        normalized_id = order_id.strip().upper()
        with sqlite3.connect(self.path, timeout=10) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM orders WHERE order_id = ?", (normalized_id,)
            ).fetchone()
            if row is None:
                connection.rollback()
                return {
                    "initiated": False,
                    "error_code": "order_not_found",
                    "message": "No order exists with that ID.",
                }

            order = dict(row)
            if order["refund_status"] != "not_requested":
                connection.commit()
                return {
                    "initiated": False,
                    "already_initiated": True,
                    "refund_id": order["refund_id"],
                    "refund_status": order["refund_status"],
                    "order_id": order["order_id"],
                    "message": "A refund has already been requested for this order.",
                }

            if not customer_confirmed:
                connection.rollback()
                return {
                    "initiated": False,
                    "error_code": "confirmation_required",
                    "message": "Explicit customer confirmation is required.",
                }

            eligibility = evaluate_refund_eligibility(order, reason, today=today)
            if not eligibility["eligible"]:
                connection.rollback()
                return {
                    "initiated": False,
                    **eligibility,
                }

            refund_id = f"RF-{token_hex(5).upper()}"
            connection.execute(
                """
                UPDATE orders
                SET refund_status = 'initiated', refund_id = ?
                WHERE order_id = ? AND refund_status = 'not_requested'
                """,
                (refund_id, normalized_id),
            )
            connection.commit()

        return {
            "initiated": True,
            "already_initiated": False,
            "refund_id": refund_id,
            "refund_status": "initiated",
            "order_id": normalized_id,
            "payment_amount_inr": order["payment_amount_inr"],
            "message": "The refund request was initiated.",
        }

    def get_refund_status(self, order_id: str) -> dict[str, Any]:
        order = self.get_order_details(order_id)
        if order is None:
            return {
                "found": False,
                "error_code": "order_not_found",
                "message": "No order exists with that ID.",
            }
        return {
            "found": True,
            "order_id": order["order_id"],
            "refund_status": order["refund_status"],
            "refund_id": order["refund_id"],
        }
