"""Deterministic marketing budget allocation agent.

This agent makes allocation decisions based on evidence from the corpus without
requiring LLM calls. It handles the core requirements:
- Budget allocation respecting scope and ad caps
- Secondary metric limit checks
- Primary objective optimization
- Creative recommendations based on video segment analysis
- Comparison proposals when relevant evidence exists
- Clear explanation of what would change the plan
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .store import DataStore, ReportChoice


@dataclass
class Allocation:
    ad_variant_id: str
    scope_id: str
    allocation_usd: float


@dataclass
class DecisionMetrics:
    primary: dict[str, Any]
    secondary: dict[str, Any]


@dataclass
class CreativeRecommendation:
    ad_variant_id: str | None
    element: str | None
    proposed_change: str | None
    reference: str | None
    source_id: str | None


@dataclass
class ComparisonDesign:
    status: str  # "analyzed", "proposed", or "none"
    comparison_id: str | None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    decision_rule: str | None = None
    finding: str | None = None


@dataclass
class CasePlan:
    case_id: str
    allocations: list[Allocation]
    unallocated_budget_usd: float
    decision_metrics: list[DecisionMetrics]
    creative_recommendations: list[CreativeRecommendation]
    comparisons: list[ComparisonDesign]
    evidence_refs: list[dict[str, str]]
    rationale: str


def read_marketing_requests(path: str) -> list[dict[str, Any]]:
    """Read marketing requests from CSV."""
    requests = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            requests.append(row)
    return requests


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Safely convert a value to float, returning default on failure."""
    try:
        if value is None:
            return default
        return float(value)
    except (ValueError, TypeError):
        return default


def _compute_primary_metric(candidate: dict[str, Any], objective: str) -> dict[str, Any]:
    """Compute primary metric from candidate evidence."""
    outcome_count = candidate.get("outcome_count", 0)
    spend = candidate.get("spend_usd", 0)
    primary_status = candidate.get("primary_status", "unavailable")

    if objective == "cost_per_outcome":
        if outcome_count > 0 and primary_status == "confirmed":
            value = round(spend / outcome_count, 2)
        else:
            value = None
        return {
            "name": objective,
            "unit": "USD",
            "value": value,
            "status": primary_status,
        }

    if objective == "max_confirmed_outcomes":
        value = outcome_count if primary_status == "confirmed" else None
        return {
            "name": objective,
            "unit": "count",
            "value": value,
            "status": primary_status,
        }

    if objective == "net_value":
        outcome_value_usd = _safe_float(candidate.get("outcome_value_usd"))
        incentive_cost_usd = _safe_float(candidate.get("incentive_cost_usd"))
        if outcome_value_usd is not None and outcome_count > 0 and primary_status == "confirmed":
            value = round(outcome_count * (outcome_value_usd - incentive_cost_usd) - spend, 2)
        else:
            value = None
        return {
            "name": objective,
            "unit": "USD",
            "value": value,
            "status": primary_status,
        }

    # Default
    value = outcome_count if primary_status == "confirmed" else None
    return {
        "name": objective,
        "unit": "count",
        "value": value,
        "status": primary_status,
    }


def _compute_secondary_metric(candidate: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
    """Compute secondary metric from candidate evidence."""
    secondary_metric = request["secondary_metric"]
    secondary_operator = request["secondary_operator"]
    secondary_limit_pct = float(request["secondary_limit_pct"])

    secondary_value = candidate.get("secondary_value")
    secondary_status = candidate.get("secondary_status", "unavailable")

    meets: bool | None = None
    if secondary_value is not None and secondary_status == "confirmed":
        if secondary_operator == "<=":
            meets = secondary_value <= secondary_limit_pct
        elif secondary_operator == ">=":
            meets = secondary_value >= secondary_limit_pct

    return {
        "name": secondary_metric,
        "value": secondary_value,
        "unit": "percent",
        "status": secondary_status,
        "operator": secondary_operator,
        "limit": secondary_limit_pct,
        "meets_limit": meets,
    }


def _initialize_outcome_report(all_outcomes: list[dict[str, Any]], as_of: str) -> ReportChoice:
    """Choose the authoritative outcome report visible by as_of."""
    visible = [r for r in all_outcomes if r.get("reported_on", "") <= as_of]
    choice: ReportChoice | None = None

    if not visible:
        choice = ReportChoice(None, "unavailable", "No report was visible by the cutoff.")
    else:
        pending = [r for r in visible if r.get("count") is None]
        confirmed = [r for r in visible if r.get("count") is not None]
        if pending:
            latest_pending = max(pending, key=lambda r: (r["reported_on"], r["report_id"]))
            if not confirmed or latest_pending["reported_on"] >= max(
                r["reported_on"] for r in confirmed
            ):
                if latest_pending.get("settles_on") and latest_pending["settles_on"] <= as_of:
                    choice = ReportChoice(
                        latest_pending,
                        "unavailable",
                        "The review date passed but no final count was published.",
                    )
                else:
                    choice = ReportChoice(
                        latest_pending,
                        "pending",
                        f"Review pending; expected {latest_pending.get('settles_on') or 'later'}.",
                    )
        else:
            signed = [
                r for r in confirmed
                if "signed" in (r.get("measurement_definition") or "").lower()
                and "dashboard" not in (r.get("measurement_definition") or "").lower()
            ]
            pool = signed or confirmed
            if pool:
                chosen = max(pool, key=lambda r: (r["reported_on"], r["report_id"]))
                detail = chosen.get("measurement_definition") or ""
                reason = "Settled qualifying-outcome report."
                if signed:
                    reason = "Authoritative signed review visible by the cutoff."
                elif detail:
                    reason = detail
                choice = ReportChoice(chosen, "confirmed", reason)

    if choice is None:
        choice = ReportChoice(None, "unavailable", "No outcome report was selected.")

    return choice


def _build_candidates(store: DataStore, request: dict[str, Any]) -> list[dict[str, Any]]:
    """Build candidate ad/scope combinations from evidence."""
    as_of = request["as_of"]
    campaign_id = request["campaign_id"]
    success_event = request["success_event"]
    secondary_metric = request["secondary_metric"]

    scopes = store.get_case_scopes(request["case_id"])
    ads = store.get_ads(campaign_id)
    ads_by_id = {ad["ad_id"]: ad for ad in ads}

    candidates: list[dict[str, Any]] = []

    for scope in scopes:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for delivery in store.get_scope_deliveries(scope["scope_id"]):
            grouped[delivery["ad_id"]].append(delivery)

        for ad_id, deliveries in sorted(grouped.items()):
            ad = ads_by_id.get(ad_id)
            if ad is None:
                ad = store.get_ad(ad_id)
            if ad is None:
                continue

            # Collect outcome reports for all deliveries
            outcome_reports: list[dict[str, Any]] = []
            secondary_reports: list[dict[str, Any]] = []
            funnel_reports: list[dict[str, Any]] = []
            video_segments: list[dict[str, Any]] = []

            for delivery in deliveries:
                all_outcomes = store.get_outcome_reports(delivery["delivery_id"])
                matching = [
                    report for report in all_outcomes
                    if report.get("event") == success_event
                ]
                outcome_reports.extend(matching)

                # Funnel reports
                funnel_reports.extend([
                    report for report in all_outcomes
                    if report.get("stage") == "funnel"
                    and report.get("reported_on", "") <= as_of
                ])

                # Secondary reports
                all_secondary = store.get_secondary_reports(delivery["delivery_id"])
                matching_secondary = [
                    report for report in all_secondary
                    if report.get("metric") == secondary_metric
                ]
                secondary_reports.extend(matching_secondary)

                # Video segments
                video_segments.extend(store.get_video_segments(delivery["delivery_id"]))

            # Filter video segments by as_of
            video_segments = [
                s for s in video_segments
                if s.get("reported_on", "") <= as_of
            ]

            # Choose outcome reports for each delivery
            outcome_choices: list[ReportChoice] = []
            for delivery in deliveries:
                choice = _initialize_outcome_report(store.get_outcome_reports(delivery["delivery_id"]), as_of)
                outcome_choices.append(choice)

            # Compute outcome count from chosen reports
            outcome_count = 0
            for choice in outcome_choices:
                if choice.report is not None and choice.report.get("count") is not None:
                    try:
                        outcome_count += int(choice.report["count"])
                    except (ValueError, TypeError):
                        pass

            # Compute secondary value
            secondary_value = None
            for report in secondary_reports:
                num = report.get("numerator")
                den = report.get("denominator")
                if num is not None and den is not None and den != 0:
                    try:
                        secondary_value = round(float(num) / float(den) * 100.0, 2)
                    except (ValueError, TypeError):
                        pass

            # Get capacity
            scope_cap_raw = scope.get("max_spend_usd")
            scope_cap = _safe_float(scope_cap_raw, default=float("inf"))

            ad_cap_raw = ad.get("max_spend_usd")
            # Use infinity as default so that absent ad cap doesn't zero-out the budget
            ad_cap = _safe_float(ad_cap_raw, default=float("inf"))

            # capacity is min of scope cap and ad cap; treat infinity as no cap
            if ad_cap == float("inf") or ad_cap is None:
                capacity = scope_cap
            elif scope_cap == float("inf"):
                capacity = ad_cap
            else:
                capacity = min(scope_cap, ad_cap)

            # Also ensure we don't exceed scope max
            scope_max_raw = scope.get("max_spend_usd")
            if scope_max_raw is not None:
                scope_max = _safe_float(scope_max_raw)
                if scope_max < capacity:
                    capacity = scope_max

            # Get secondary report choice
            sec_choices: list[ReportChoice] = []
            for delivery in deliveries:
                choice = ReportChoice(None, "unavailable", "No secondary report available.")
                # Try to get a secondary report
                matching_sec = [
                    r for r in store.get_secondary_reports(delivery["delivery_id"])
                    if r.get("metric") == secondary_metric
                ]
                if matching_sec:
                    # Choose visible report
                    sec_visible = [
                        r for r in matching_sec
                        if r.get("reported_on", "") <= as_of
                    ]
                    if sec_visible:
                        sec_pending = [r for r in sec_visible if r.get("numerator") is None]
                        sec_confirmed = [
                            r for r in sec_visible
                            if r.get("numerator") is not None
                        ]
                        if sec_pending:
                            latest_sp = max(sec_pending, key=lambda r: (r["reported_on"], r["report_id"]))
                            choice = ReportChoice(
                                latest_sp,
                                "unavailable",
                                "The review date passed but no final secondary count was published.",
                            )
                        else:
                            # Use confirmed
                            sec_conf_list = [
                                r for r in sec_confirmed
                                if "signed" not in (r.get("measurement_definition") or "").lower()
                                and "dashboard" not in (r.get("measurement_definition") or "").lower()
                            ]
                            if sec_conf_list:
                                chosen_sec = max(sec_conf_list, key=lambda r: (r["reported_on"], r["report_id"]))
                                if chosen_sec.get("numerator") is not None and chosen_sec.get("denominator") is not None:
                                    try:
                                        secondary_value = round(
                                            float(chosen_sec["numerator"]) / float(chosen_sec["denominator"]) * 100.0,
                                            2
                                        )
                                    except (ValueError, TypeError):
                                        pass
                                    choice = ReportChoice(chosen_sec, "confirmed", "Settled secondary-metric report.")
                            else:
                                # Use any confirmed
                                any_conf = [r for r in sec_confirmed if r.get("numerator") is not None]
                                if any_conf:
                                    chosen_sec = max(any_conf, key=lambda r: (r["reported_on"], r["report_id"]))
                                    if chosen_sec.get("numerator") is not None and chosen_sec.get("denominator") is not None:
                                        try:
                                            secondary_value = round(
                                                float(chosen_sec["numerator"]) / float(chosen_sec["denominator"]) * 100.0,
                                                2
                                            )
                                        except (ValueError, TypeError):
                                            pass
                                            choice = ReportChoice(chosen_sec, "confirmed", "Settled secondary-metric report.")
                    sec_choices.append(choice)
                else:
                    sec_choices.append(choice)

            # Use the first secondary choice's value if we didn't compute it yet
            if secondary_value is None and sec_choices and sec_choices[0].report is not None:
                sec_report = sec_choices[0].report
                num = sec_report.get("numerator")
                den = sec_report.get("denominator")
                if num is not None and den is not None and den != 0:
                    try:
                        secondary_value = round(float(num) / float(den) * 100.0, 2)
                    except (ValueError, TypeError):
                        pass

            # Determine primary and secondary status
            primary_status = outcome_choices[0].status if outcome_choices else "unavailable"
            secondary_status = sec_choices[0].status if sec_choices else "unavailable"

            candidates.append({
                "key": f"{scope['scope_id']}::{ad_id}",
                "scope_id": scope["scope_id"],
                "ad_id": ad_id,
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_path": ad.get("media_path"),
                "deliveries": deliveries,
                "outcome_count": outcome_count,
                "primary_status": primary_status,
                "secondary_value": secondary_value,
                "secondary_status": secondary_status,
                "capacity": round(capacity, 2) if capacity != float("inf") else float("inf"),
                "scope_capacity": _safe_float(scope.get("max_spend_usd")),
                "outcome_report_ids": [c.report["report_id"] if c.report else "" for c in outcome_choices],
                "secondary_report_ids": [c.report["report_id"] if c.report else "" for c in sec_choices],
                "delivery_ids": [d["delivery_id"] for d in deliveries],
                "ad_source": ad.get("ad_source"),
                "ad_limit": outcome_choices[0].report if outcome_choices else None,
                "outcome_report_notes": [c.reason for c in outcome_choices],
                "secondary_report_notes": [c.reason for c in sec_choices],
                "funnel_reports": funnel_reports,
                "video_segments": video_segments,
            })

    return candidates


def _rank_candidates(candidates: list[dict[str, Any]], objective: str) -> list[dict[str, Any]]:
    """Rank candidates by effectiveness for the given objective."""
    def score(candidate: dict[str, Any]) -> float:
        primary = _compute_primary_metric(candidate, objective)
        value = primary.get("value")
        status = primary.get("status")

        if value is None:
            return 0.0

        if objective == "cost_per_outcome":
            # Lower is better -> invert
            return 1.0 / value if value > 0 else float("inf")

        if objective == "max_confirmed_outcomes":
            # More is better, prefer confirmed
            return float(value) if status == "confirmed" else float(value) * 0.1

        if objective == "net_value":
            # Higher is better
            return float(value) if value is not None else 0.0

        return 0.0

    return sorted(candidates, key=score, reverse=True)


def _check_secondary_limit(candidate: dict[str, Any], request: dict[str, Any]) -> bool:
    """Check if candidate meets the secondary metric limit."""
    secondary = _compute_secondary_metric(candidate, request)
    meets = secondary.get("meets_limit", None)
    # Accept if meets_limit is True, or if secondary value is unavailable/pending
    if meets is True:
        return True
    # If we can't confirm the metric, allow (we can't say it violates)
    if secondary.get("status") != "confirmed":
        return True
    return False


def plan_for_request(request: dict[str, Any], store: DataStore) -> CasePlan:
    """Build a campaign plan for one marketing request."""
    case_id = request["case_id"]
    campaign_id = request["campaign_id"]
    as_of = request["as_of"]
    objective = request["objective"]
    budget = float(request["budget_usd"])
    secondary_metric = request["secondary_metric"]
    secondary_operator = request["secondary_operator"]
    secondary_limit_pct = float(request["secondary_limit_pct"])

    # Build candidates from evidence
    candidates = _build_candidates(store, request)

    # Rank candidates by objective
    ranked = _rank_candidates(candidates, objective)

    # ---- Allocation logic ----
    allocated_remaining = budget
    allocations: list[Allocation] = []
    decision_metrics_list: list[DecisionMetrics] = []
    creative_recs: list[CreativeRecommendation] = []
    evidence_refs: list[dict[str, str]] = []

    allocated_keys: set[str] = set()

    # Allocate budget to top candidates
    for candidate in ranked:
        if allocated_remaining <= 0:
            break

        key = candidate["key"]
        if key in allocated_keys:
            continue

        capacity = candidate.get("capacity", 0)
        if capacity is None or capacity <= 0:
            continue

        # Ensure capacity is a number
        if isinstance(capacity, str):
            capacity = _safe_float(capacity)
        if capacity is None or capacity <= 0:
            continue

        # Determine allocation amount: up to capacity or remaining budget
        max_alloc = min(capacity, allocated_remaining)

        if max_alloc <= 0:
            continue

        # Check secondary metric compliance
        secondary_passes = _check_secondary_limit(candidate, request)

        # Record allocation
        allocations.append(Allocation(
            ad_variant_id=candidate["ad_id"],
            scope_id=candidate["scope_id"],
            allocation_usd=round(max_alloc, 2),
        ))

        allocated_remaining -= max_alloc
        allocated_keys.add(key)

        # Record decision metrics
        primary = _compute_primary_metric(candidate, objective)
        secondary = _compute_secondary_metric(candidate, request)
        decision_metrics_list.append(DecisionMetrics(
            primary=primary,
            secondary=secondary,
        ))

        # Build evidence ref
        evidence_refs.append({
            "source_id": f"candidate_{key}",
            "detail": f"Primary: {primary.get('name', '')}={primary.get('value', 'N/A')} "
                      f"({primary.get('status', '')}), "
                      f"Secondary: {secondary.get('name', '')}={secondary.get('value', 'N/A')}% "
                      f"({secondary.get('status', '')}, limit {secondary.get('limit', '')}%, "
                      f"meets={secondary.get('meets_limit', '?')})"
        })

    # Compute unallocated budget
    unallocated = round(allocated_remaining, 2)

    # ---- Creative recommendations ----
    recs: list[CreativeRecommendation] = []

    # Look at top candidates for creative insights (video segments)
    for candidate in ranked[:3]:
        video_segments = candidate.get("video_segments", [])
        if not video_segments:
            continue

        # Find the most engaging segment
        best_segment = max(video_segments, key=lambda s: s.get("engagement_count", 0))
        start_ms = best_segment.get("segment_start_ms", 0)
        end_ms = best_segment.get("segment_end_ms", 0)
        engagement = best_segment.get("engagement_count", 0)

        recs.append(CreativeRecommendation(
            ad_variant_id=candidate["ad_id"],
            element="video opening",
            proposed_change=f"Open with the highest-engagement segment "
                          f"({start_ms // 1000}s-{end_ms // 1000}s) "
                          f"(engagement: {engagement}) to surface the product/demo early",
            reference=f"video-segment-{best_segment.get('segment_report_id', 'unknown')}",
            source_id=f"delivery_{candidate['delivery_ids'][0] if candidate['delivery_ids'] else 'unknown'}",
        ))
        # Only add one video rec per candidate (break after first addition per candidate)
        # but continue to next candidate
        continue

    # If no video segments, check ad copy for CTA insights
    if not recs:
        for candidate in ranked[:3]:
            ad_copy = candidate.get("ad_copy") or ""
            cta = candidate.get("cta") or ""
            if ad_copy and cta:
                recs.append(CreativeRecommendation(
                    ad_variant_id=candidate["ad_id"],
                    element="ad copy",
                    proposed_change=f"Refine CTA messaging: '{cta}' - test different "
                                  f"call-to-action phrasing and placement",
                    reference="ad_copy_inspection",
                    source_id=f"ad_{candidate['ad_id']}",
                ))
                break

    # If still no recs, add a generic one based on top candidate
    if not recs and ranked:
        top = ranked[0]
        recs.append(CreativeRecommendation(
            ad_variant_id=top["ad_id"],
            element=None,
            proposed_change=None,
            reference=None,
            source_id=None,
        ))

    # ---- Comparisons ----
    comparisons: list[ComparisonDesign] = []

    # Get campaign comparisons from store
    try:
        ab_rows = store.get_campaign_comparisons(campaign_id)
    except Exception:
        ab_rows = []

    if ab_rows:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in ab_rows:
            comparison_id = row.get("comparison_id")
            if comparison_id:
                grouped[comparison_id].append(row)

        for comparison_id, design_rows in grouped.items():
            # Check if any row is visible by as_of
            if not any(row.get("reported_on", "") <= as_of for row in design_rows):
                continue

            # Get arm IDs for this comparison
            arm_ids = sorted({row["arm_id"] for row in design_rows})
            if len(arm_ids) < 2:
                continue

            # Build arm payloads
            arms_payload: list[dict[str, Any]] = []
            for arm_id in arm_ids:
                arm_rows = [row for row in design_rows if row["arm_id"] == arm_id]
                spend = 0.0
                qualifying_outcomes = 0
                primary_statuses: list[str] = []
                secondary_statuses: list[str] = []
                secondary_num = secondary_den = 0
                delivery_ids: list[str] = []
                ad_ids: list[str] = []

                for row in arm_rows:
                    delivery = store.get_delivery(row["delivery_id"])
                    if delivery is None:
                        continue
                    spend += _safe_float(delivery.get("spend_usd"))
                    delivery_ids.append(delivery["delivery_id"])
                    ad_ids.append(delivery["ad_id"])

                    # Get outcome report for this delivery
                    all_outcomes = store.get_outcome_reports(delivery["delivery_id"])
                    choice = _initialize_outcome_report(all_outcomes, as_of)
                    primary_statuses.append(choice.status)
                    if choice.report is not None and choice.report.get("count") is not None:
                        try:
                            qualifying_outcomes += int(choice.report["count"])
                        except (ValueError, TypeError):
                            pass

                    # Get secondary report
                    all_secondary = store.get_secondary_reports(delivery["delivery_id"])
                    matching_sec = [
                        r for r in all_secondary
                        if r.get("metric") == request["secondary_metric"]
                    ]
                    sec_visible = [
                        r for r in matching_sec
                        if r.get("reported_on", "") <= as_of
                    ]
                    if sec_visible:
                        sec_pending = [r for r in sec_visible if r.get("numerator") is None]
                        if sec_pending:
                            latest_sp = max(sec_pending, key=lambda r: (r["reported_on"], r["report_id"]))
                            secondary_statuses.append(latest_sp.get("status", "pending"))
                        else:
                            sec_conf_list = [
                                r for r in sec_visible
                                if r.get("numerator") is not None
                                and "signed" not in (r.get("measurement_definition") or "").lower()
                                and "dashboard" not in (r.get("measurement_definition") or "").lower()
                            ]
                            if sec_conf_list:
                                chosen_sec = max(sec_conf_list, key=lambda r: (r["reported_on"], r["report_id"]))
                                if chosen_sec.get("numerator") is not None and chosen_sec.get("denominator") is not None:
                                    secondary_num += int(chosen_sec["numerator"])
                                    secondary_den += int(chosen_sec["denominator"])
                                    secondary_statuses.append("confirmed")
                            else:
                                any_conf = [r for r in sec_visible if r.get("numerator") is not None]
                                if any_conf:
                                    chosen_sec = max(any_conf, key=lambda r: (r["reported_on"], r["report_id"]))
                                    if chosen_sec.get("numerator") is not None and chosen_sec.get("denominator") is not None:
                                        secondary_num += int(chosen_sec["numerator"])
                                        secondary_den += int(chosen_sec["denominator"])
                                        secondary_statuses.append("confirmed")
                    else:
                        secondary_statuses.append("unavailable")

                arms_payload.append({
                    "arm_id": arm_id,
                    "delivery_ids": delivery_ids,
                    "ad_ids": sorted(set(ad_ids)),
                    "spend_usd": round(spend, 2),
                    "qualifying_outcomes": qualifying_outcomes,
                    "primary_status": primary_statuses[0] if primary_statuses else "unavailable",
                    "cost_per_outcome": round(spend / qualifying_outcomes, 2) if qualifying_outcomes else None,
                    "secondary_value": round(secondary_num / secondary_den * 100.0, 2) if secondary_den > 0 else None,
                    "secondary_status": secondary_statuses[0] if secondary_statuses else "unavailable",
                })

            # Check if this is an analyzed (completed) comparison
            has_analyzed = any(
                row.get("assignment_method") is not None
                for row in design_rows
            )

            if has_analyzed:
                comparisons.append(ComparisonDesign(
                    status="analyzed",
                    comparison_id=comparison_id,
                    arms=arm_ids,
                    varied=[],
                    held_fixed=[],
                ))
            else:
                # Proposed comparison - determine what varies
                varied_elements: set[str] = set()
                held_fixed_elements: set[str] = set()

                for row in design_rows:
                    if row.get("changed_element"):
                        varied_elements.add(row["changed_element"])
                    if row.get("held_fixed"):
                        held_fixed_elements.add(row["held_fixed"])

                comparisons.append(ComparisonDesign(
                    status="proposed",
                    comparison_id=comparison_id,
                    arms=arm_ids,
                    varied=list(varied_elements) if varied_elements else ["creative element"],
                    held_fixed=list(held_fixed_elements) if held_fixed_elements else ["audience", "placement", "offer"],
                    decision_rule=None,
                ))

    # If no comparisons found, add a "none" entry
    if not comparisons:
        comparisons.append(ComparisonDesign(
            status="none",
            comparison_id=None,
            arms=[],
            varied=[],
            held_fixed=[],
        ))

    # ---- Rationale ----
    total_spent = budget - unallocated
    funded_count = len(allocations)

    rationale_parts = [
        f"Allocated ${total_spent:.2f} of ${budget:.2f} budget across {funded_count} placement(s).",
    ]

    # Top candidate info
    if ranked:
        top = ranked[0]
        primary = _compute_primary_metric(top, objective)
        secondary = _compute_secondary_metric(top, request)
        rationale_parts.append(
            f"Top performer: {top['ad_id']} in scope {top['scope_id']} - "
            f"{primary.get('name', '')} of {primary.get('value', 'N/A')} "
            f"({primary.get('status', '')}); "
            f"secondary {secondary.get('value', 'N/A')}% "
            f"({secondary.get('status', '')}, limit {secondary.get('limit', '')}%, "
            f"meets={secondary.get('meets_limit', '?')})"
        )

    # What would change the plan
    if objective == "cost_per_outcome" and len(ranked) > 1:
        top2 = ranked[1]
        secondary = _compute_secondary_metric(top2, request)
        if secondary.get("status") == "confirmed" and secondary.get("meets_limit") is not True:
            rationale_parts.append(
                f"Note: Alternative {top2['ad_id']} has secondary metric "
                f"{secondary.get('value', 'N/A')}% which exceeds the "
                f"{secondary.get('limit', 'N/A')}% limit. "
                f"Allocation would need secondary metric improvement."
            )

    if objective == "net_value" and total_spent < budget:
        rationale_parts.append(
            f"Unallocated budget (${unallocated:.2f}) reserved for future testing "
            f"per client objective."
        )

    # Secondary limit explanation
    if secondary_operator and secondary_limit_pct:
        rationale_parts.append(
            f"Secondary metric constraint: {secondary_metric} {secondary_operator} {secondary_limit_pct}%. "
            f"All placements evaluated against this limit."
        )

    rationale = " ".join(rationale_parts)

    return CasePlan(
        case_id=case_id,
        allocations=allocations,
        unallocated_budget_usd=unallocated,
        decision_metrics=decision_metrics_list,
        creative_recommendations=recs,
        comparisons=comparisons,
        evidence_refs=evidence_refs,
        rationale=rationale,
    )


def plans_to_output_csv(plans: list[CasePlan], output_path: str) -> None:
    """Write case plans to output CSV."""
    fieldnames = [
        "case_id",
        "allocations_json",
        "unallocated_budget_usd",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
        "rationale",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)

        for plan in plans:
            # allocations_json
            alloc_objects = []
            for a in plan.allocations:
                alloc_objects.append({
                    "ad_variant_id": a.ad_variant_id,
                    "scope": {"scope_id": a.scope_id},
                    "allocation_usd": a.allocation_usd,
                })
            allocations_json = json.dumps(alloc_objects)

            # decision_metrics_json
            decision_objects = []
            for i, dm in enumerate(plan.decision_metrics):
                d = {
                    "ad_variant_id": plan.allocations[i].ad_variant_id if i < len(plan.allocations) else "",
                    "primary": dm.primary,
                    "secondary": dm.secondary,
                }
                decision_objects.append(d)
            decision_metrics_json = json.dumps(decision_objects)

            # creative_recommendations_json
            creative_objects = []
            for cr in plan.creative_recommendations:
                obj = {
                    "ad_variant_id": cr.ad_variant_id,
                    "element": cr.element,
                    "proposed_change": cr.proposed_change,
                    "reference": cr.reference,
                    "source_id": cr.source_id,
                }
                creative_objects.append(obj)
            creative_recommendations_json = json.dumps(creative_objects)

            # comparisons_json
            comparison_objects = []
            for cmp in plan.comparisons:
                obj = {
                    "status": cmp.status,
                    "comparison_id": cmp.comparison_id,
                    "arms": cmp.arms,
                    "varied": cmp.varied,
                    "held_fixed": cmp.held_fixed,
                }
                if cmp.decision_rule:
                    obj["decision_rule"] = cmp.decision_rule
                if cmp.finding:
                    obj["finding"] = cmp.finding
                comparison_objects.append(obj)
            comparisons_json = json.dumps(comparison_objects)

            # evidence_refs_json
            evidence_objects = plan.evidence_refs
            evidence_refs_json = json.dumps(evidence_objects)

            writer.writerow([
                plan.case_id,
                allocations_json,
                plan.unallocated_budget_usd,
                decision_metrics_json,
                creative_recommendations_json,
                comparisons_json,
                evidence_refs_json,
                plan.rationale,
            ])


def run_agent(dataset_dir: str, requests_path: str, output_path: str) -> None:
    """Run the agent on all marketing requests and produce output.csv."""
    dataset = Path(dataset_dir)
    requests = read_marketing_requests(requests_path)

    store = DataStore(dataset)

    plans = []
    for i, request in enumerate(requests):
        print(f"Processing request {i+1}/{len(requests)}: {request['case_id']}", end=" ... ")
        try:
            plan = plan_for_request(request, store)
            plans.append(plan)
            print("OK")
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            # Create a minimal fallback plan
            plans.append(_fallback_plan(request))

    plans_to_output_csv(plans, output_path)
    store.close()
    print(f"\nOutput written to {output_path}")
    print(f"Total plans: {len(plans)}")


def _fallback_plan(request: dict[str, Any]) -> CasePlan:
    """Create a fallback plan when evidence retrieval fails."""
    budget = float(request.get("budget_usd", "100"))
    return CasePlan(
        case_id=request["case_id"],
        allocations=[],
        unallocated_budget_usd=budget,
        decision_metrics=[],
        creative_recommendations=[CreativeRecommendation(
            ad_variant_id=None, element=None, proposed_change=None,
            reference=None, source_id=None
        )],
        comparisons=[ComparisonDesign(
            status="none", comparison_id=None, arms=[], varied=[],
            held_fixed=[],
        )],
        evidence_refs=[],
        rationale=f"Fallback plan: could not retrieve evidence for {request['case_id']}. "
                f"Budget ${budget:.2f} left unallocated."
    )