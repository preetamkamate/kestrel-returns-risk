"""Operations policy financial impact modeling and decision threshold optimization."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    POLICY_CALL_PREVENTION_RATE,
    POLICY_CONFIRMATION_CALL_COST_INR,
    POLICY_HOLD_CANCELLATION_RATE,
    POLICY_RETURN_COST_INR,
)

# Conservative contribution-margin assumption for cancelled good orders when held >24h.
# Since ops-policy.pdf specifies the 12% cancellation rate and Rs 1,150 return cost
# without stating gross margin %, we parameterize it transparently and report sensitivity.
DEFAULT_GROSS_MARGIN_RATE: float = 0.28


def calculate_break_even_probabilities(
    return_cost_inr: float = POLICY_RETURN_COST_INR,
    call_cost_inr: float = POLICY_CONFIRMATION_CALL_COST_INR,
    call_prevention_rate: float = POLICY_CALL_PREVENTION_RATE,
    hold_cancel_rate: float = POLICY_HOLD_CANCELLATION_RATE,
    avg_order_value_inr: float = 6500.0,
    gross_margin_rate: float = DEFAULT_GROSS_MARGIN_RATE,
) -> dict[str, float]:
    """Compute policy-grounded break-even return probabilities for interventions."""
    call_break_even = call_cost_inr / (call_prevention_rate * return_cost_inr)
    hold_cancel_margin_cost = hold_cancel_rate * avg_order_value_inr * gross_margin_rate
    return {
        "call_break_even_prob": round(float(call_break_even), 4),
        "expected_return_loss_per_return_inr": float(return_cost_inr),
        "expected_call_cost_inr": float(call_cost_inr),
        "estimated_hold_cancel_loss_per_held_good_order_inr": round(float(hold_cancel_margin_cost), 2),
    }


def simulate_decision_strategies(
    val_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    gross_margin_rate: float = DEFAULT_GROSS_MARGIN_RATE,
) -> dict[str, Any]:
    """Compare baseline, naive flag-and-hold, and Shield-safe tiered decision strategies.

    All rupee estimates are derived from Operations Policy v4.1 figures on unseen
    chronological validation orders and are explicitly estimates, not guarantees.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    order_values = pd.to_numeric(val_df["order_value_inr"], errors="coerce").fillna(5000.0).to_numpy(dtype=float)
    shield_mask = (
        val_df["shield_member_bin"].to_numpy(dtype=int) == 1
        if "shield_member_bin" in val_df.columns
        else np.zeros(len(val_df), dtype=bool)
    )

    n_orders = len(y_true_arr)
    actual_returns = int(y_true_arr.sum())
    baseline_return_cost = float(actual_returns * POLICY_RETURN_COST_INR)

    # Optimize tiered thresholds (t_call, t_hold) on expected net rupee impact
    # Break-even for pre-dispatch call: 45 / (0.35 * 1150) = 0.1118; test a clean grid above it
    best_tiered: dict[str, Any] | None = None
    best_net_benefit = -1e12

    for t_call in np.round(np.linspace(0.08, 0.36, 8), 2):
        for t_hold in np.round(np.linspace(max(t_call + 0.12, 0.30), 0.78, 9), 2):
            # Non-Shield >= t_hold -> Manual Verification Hold (assume verification prevents 65% of
            # returns on verified orders, while 12% of held orders cancel if held >24h)
            hold_mask = (y_prob_arr >= t_hold) & (~shield_mask)
            # Medium risk OR Shield VIP >= t_call -> Pre-dispatch Confirmation Call (prevents 35% of returns, 0% hold cancel)
            call_mask = ((y_prob_arr >= t_call) & (~hold_mask))

            res = _evaluate_single_strategy(
                name="Recommended Tiered Strategy (Call + Selective Non-Shield Hold)",
                y_true=y_true_arr,
                order_values=order_values,
                shield_mask=shield_mask,
                call_mask=call_mask,
                hold_mask=hold_mask,
                gross_margin_rate=gross_margin_rate,
                t_call=float(t_call),
                t_hold=float(t_hold),
            )
            if res["estimated_net_savings_inr"] > best_net_benefit:
                best_net_benefit = res["estimated_net_savings_inr"]
                best_tiered = res

    assert best_tiered is not None
    t_hold_ref = best_tiered["t_hold"]

    # Naive strategy requested initially by Ritu: hold ALL flagged orders (including Shield VIPs)
    naive_hold_mask = y_prob_arr >= t_hold_ref
    naive_res = _evaluate_single_strategy(
        name="Naive Flag & Hold (Hold All Flagged Orders >24h)",
        y_true=y_true_arr,
        order_values=order_values,
        shield_mask=shield_mask,
        call_mask=np.zeros(n_orders, dtype=bool),
        hold_mask=naive_hold_mask,
        gross_margin_rate=gross_margin_rate,
        t_call=None,
        t_hold=float(t_hold_ref),
    )

    # Call-only strategy (zero holds, zero 12% cancellations)
    call_only_mask = y_prob_arr >= best_tiered["t_call"]
    call_only_res = _evaluate_single_strategy(
        name="Confirmation Call Only (No Holds)",
        y_true=y_true_arr,
        order_values=order_values,
        shield_mask=shield_mask,
        call_mask=call_only_mask,
        hold_mask=np.zeros(n_orders, dtype=bool),
        gross_margin_rate=gross_margin_rate,
        t_call=float(best_tiered["t_call"]),
        t_hold=None,
    )

    return {
        "policy_parameters": {
            "return_cost_inr": POLICY_RETURN_COST_INR,
            "confirmation_call_cost_inr": POLICY_CONFIRMATION_CALL_COST_INR,
            "call_return_prevention_rate": POLICY_CALL_PREVENTION_RATE,
            "hold_cancellation_rate": POLICY_HOLD_CANCELLATION_RATE,
            "assumed_gross_margin_rate": gross_margin_rate,
        },
        "validation_orders_count": n_orders,
        "validation_actual_returns": actual_returns,
        "baseline_do_nothing_cost_inr": round(baseline_return_cost, 2),
        "recommended_thresholds": {
            "medium_risk_call_threshold": best_tiered["t_call"],
            "high_risk_hold_threshold": best_tiered["t_hold"],
        },
        "strategies": [
            {
                "name": "Baseline (No Intervention)",
                "t_call": None,
                "t_hold": None,
                "orders_called": 0,
                "orders_held": 0,
                "shield_orders_held": 0,
                "estimated_cancellations": 0.0,
                "estimated_returns_prevented": 0.0,
                "gross_return_savings_inr": 0.0,
                "intervention_call_cost_inr": 0.0,
                "false_positive_hold_cancel_loss_inr": 0.0,
                "remaining_false_negative_return_cost_inr": round(baseline_return_cost, 2),
                "estimated_net_savings_inr": 0.0,
                "notes": "All returned orders incur Rs 1,150 operational loss on top of refund.",
            },
            naive_res,
            call_only_res,
            best_tiered,
        ],
        "break_even": calculate_break_even_probabilities(
            avg_order_value_inr=float(np.mean(order_values)) if n_orders else 6500.0,
            gross_margin_rate=gross_margin_rate,
        ),
        "disclaimer": (
            "All financial impacts are validation-based estimates using Operations Policy v4.1 "
            "unit costs and assumed 28% contribution margin on cancelled good orders, not guaranteed savings."
        ),
    }


def _evaluate_single_strategy(
    *,
    name: str,
    y_true: np.ndarray,
    order_values: np.ndarray,
    shield_mask: np.ndarray,
    call_mask: np.ndarray,
    hold_mask: np.ndarray,
    gross_margin_rate: float,
    t_call: float | None,
    t_hold: float | None,
) -> dict[str, Any]:
    """Compute policy-aligned costs & estimated savings for a given call/hold allocation."""
    # Pre-dispatch call prevents 35% of returns on true returns called
    called_true_returns = float(np.sum(call_mask & (y_true == 1)))
    returns_prevented_by_call = called_true_returns * POLICY_CALL_PREVENTION_RATE
    call_cost_inr = float(np.sum(call_mask) * POLICY_CONFIRMATION_CALL_COST_INR)

    # Dispatch holds (>24h): 12% cancel across held orders.
    # For a held true-return order: holding prevents the return if cancelled (or verified),
    # modeled conservatively as preventing 50% of returns via manual review/cancellation;
    # for a held good order (false positive): 12% cancel -> lost gross margin = 0.12 * order_value * margin.
    held_true_returns = float(np.sum(hold_mask & (y_true == 1)))
    held_false_positives = hold_mask & (y_true == 0)
    returns_prevented_by_hold = held_true_returns * 0.50

    fp_hold_cancel_loss = float(
        np.sum(order_values[held_false_positives] * POLICY_HOLD_CANCELLATION_RATE * gross_margin_rate)
    )
    total_cancellations = float(np.sum(hold_mask) * POLICY_HOLD_CANCELLATION_RATE)

    total_prevented = returns_prevented_by_call + returns_prevented_by_hold
    gross_savings = float(total_prevented * POLICY_RETURN_COST_INR)
    remaining_returns = float(np.sum(y_true)) - total_prevented
    remaining_fn_cost = float(max(0.0, remaining_returns) * POLICY_RETURN_COST_INR)
    net_savings = gross_savings - call_cost_inr - fp_hold_cancel_loss

    return {
        "name": name,
        "t_call": t_call,
        "t_hold": t_hold,
        "orders_called": int(np.sum(call_mask)),
        "orders_held": int(np.sum(hold_mask)),
        "shield_orders_held": int(np.sum(hold_mask & shield_mask)),
        "estimated_cancellations": round(total_cancellations, 1),
        "estimated_returns_prevented": round(total_prevented, 1),
        "gross_return_savings_inr": round(gross_savings, 2),
        "intervention_call_cost_inr": round(call_cost_inr, 2),
        "false_positive_hold_cancel_loss_inr": round(fp_hold_cancel_loss, 2),
        "remaining_false_negative_return_cost_inr": round(remaining_fn_cost, 2),
        "estimated_net_savings_inr": round(net_savings, 2),
    }


def classify_order_action(
    probability: float,
    shield_member: bool,
    t_call: float,
    t_hold: float,
) -> tuple[str, str]:
    """Map predicted return probability + Shield status to risk tier and recommended ops action."""
    if probability >= t_hold:
        if shield_member:
            return (
                "High",
                "Priority Pre-Dispatch Confirmation Call (Rs 45) — Shield VIP (Do Not Auto-Hold)",
            )
        return (
            "High",
            "Manual Operations Review / Pre-Dispatch Verification Hold (Risk >= Hold Threshold)",
        )
    if probability >= t_call:
        return (
            "Medium",
            "Pre-Dispatch Confirmation Call (Rs 45) to verify address, model fit & intent",
        )
    return (
        "Low",
        "Auto-Dispatch (Low return risk; no manual intervention needed)",
    )
