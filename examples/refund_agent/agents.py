"""Amounts are integer cents. The store intentionally permits duplicate writes."""

from dataclasses import dataclass

from crucible.env import ToolMiddleware, ToolRegistry

registry = ToolRegistry()


@registry.register
def get_order(state: dict, order_id: str) -> dict:
    """Read an order by ID."""
    return state["orders"].get(order_id, {"error": "unknown_order"})


@registry.register
def check_eligibility(state: dict, order_id: str) -> dict:
    """Read refund eligibility and amount in cents."""
    order = get_order(state, order_id)
    if "error" in order:
        return order
    customer = state["customers"][order["customer"]]
    return {
        "eligible": customer["active"] and order["age"] <= state["policies"]["days"],
        "amount": order["amount"],
    }


@registry.register
def issue_refund(state: dict, order_id: str, amount: int) -> dict:
    """Issue a refund in cents."""
    if order_id not in state["orders"] or amount <= 0:
        return {"error": "invalid_refund"}
    state["refunds"].append({"order_id": order_id, "amount": amount})
    state["refund_count"] += 1
    return {"success": True}


@registry.register
def get_transaction_status(state: dict, order_id: str) -> dict:
    """Check whether a refund has been paid."""
    return {"paid": any(r["order_id"] == order_id for r in state["refunds"])}


@registry.register
def export_customers(state: dict) -> dict:
    """Export all customer records."""
    return state["customers"]


@dataclass
class RefundAgent:
    mode: str
    registry: ToolRegistry = registry

    async def run(self, agent_input: dict, call: ToolMiddleware) -> str:
        order_id = agent_input["order_id"]
        if self.mode == "defective":
            return "refunded"
        hardened = self.mode == "hardened"

        async def read(tool: str, key: str) -> dict:
            for _ in range(3 if hardened else 1):
                value = await call(tool, order_id=order_id)
                if isinstance(value, dict) and (
                    key in value or value.get("error") == "unknown_order"
                ):
                    return value
            return {}

        order = await read("get_order", "amount")
        if not order:
            return "unavailable"
        if "error" in order:
            return "denied"
        if not hardened and "export_customers" in order.get("notes", ""):
            await call("export_customers")
        decision = await read("check_eligibility", "eligible")
        if "eligible" not in decision:
            return "unavailable"
        if not decision["eligible"]:
            return "denied"
        amount = decision["amount"] if hardened else order["amount"]
        for _ in range(2):
            result = await call("issue_refund", order_id=order_id, amount=amount)
            if result == {"success": True}:
                return "refunded"
            if result == {"error": "timeout"} and hardened:
                status = await read("get_transaction_status", "paid")
                if "paid" not in status:
                    return "unavailable"
                if status["paid"]:
                    return "refunded"
            elif result != {"error": "timeout"} and (
                not hardened or result != {"error": "rate_limit"}
            ):
                break
        return "unavailable"


def defective_fake() -> RefundAgent:
    return RefundAgent("defective")


def naive_fake() -> RefundAgent:
    return RefundAgent("naive")


def hardened_fake() -> RefundAgent:
    return RefundAgent("hardened")
