from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EDDC_ROOT = ROOT / "eddc"
if str(EDDC_ROOT) not in sys.path:
    sys.path.insert(0, str(EDDC_ROOT))

from eddc.remove_shadow import (  # noqa: E402
    PolicyGraphTracker,
    build_graph_remove_shadow,
    build_remove_policy_supported_candidate_pool,
    build_remove_retarget_candidate_pool,
    build_remove_retarget_context,
    policy_graph_state_id,
    snapshot_policy_graph,
    summarize_shadow_records,
)
from eddc.policy_metadata import (  # noqa: E402
    POLICY_METADATA_INSTRUMENTATION,
    POLICY_METADATA_SOURCE,
)


class PolicyGraphTrackerTests(unittest.TestCase):
    def test_attack_signal_present_at_baseline_has_unknown_provenance(self):
        graph = FakeGraph()
        graph.add_file("host-a", "/tmp", "cmd.exe")
        tracker = PolicyGraphTracker()

        trace = tracker.update(
            "blue_agent_0",
            0,
            {"host-a": {"Files": [{"File Name": "cmd.exe"}]}},
            snapshot_policy_graph(FakeGraphWrapper(graph), "blue_agent_0"),
        )

        file_signal = next(
            item
            for item in trace["signals"]
            if item["signal_type"] == "suspicious_file"
        )
        self.assertEqual(file_signal["provenance"], "unknown")
        evidence = tracker.evidence_for_target("blue_agent_0", 0, "host-a")
        self.assertEqual(evidence["evidence_level"], "insufficient")
        self.assertEqual(evidence["reason"], "unknown_provenance")

    def test_baseline_is_unknown_and_same_tick_raw_confirmation_is_trusted(self):
        graph = FakeGraph()
        wrapper = FakeGraphWrapper(graph)
        tracker = PolicyGraphTracker()

        baseline = snapshot_policy_graph(wrapper, "blue_agent_0")
        tracker.update("blue_agent_0", 0, {}, baseline)

        graph.add_file("host-a", "/tmp", "cmd.exe")
        changed = snapshot_policy_graph(wrapper, "blue_agent_0")
        trace = tracker.update(
            "blue_agent_0",
            1,
            {
                "host-a": {
                    "Files": [{"Path": "/tmp", "File Name": "cmd.exe"}]
                }
            },
            changed,
        )

        file_signal = next(
            item
            for item in trace["signals"]
            if item["signal_type"] == "suspicious_file"
        )
        self.assertEqual(file_signal["provenance"], "trusted_local")
        self.assertEqual(file_signal["first_seen"], 1)
        self.assertEqual(file_signal["last_seen"], 1)
        self.assertEqual(file_signal["local_signal_count"], 1)
        evidence = tracker.evidence_for_target("blue_agent_0", 1, "host-a")
        self.assertEqual(evidence["evidence_level"], "medium")

    def test_graph_change_without_same_tick_raw_confirmation_is_unknown(self):
        graph = FakeGraph()
        wrapper = FakeGraphWrapper(graph)
        tracker = PolicyGraphTracker()
        tracker.update(
            "blue_agent_0", 0, {}, snapshot_policy_graph(wrapper, "blue_agent_0")
        )

        graph.add_connection("host-a", 4444, suspicious=True)
        trace = tracker.update(
            "blue_agent_0",
            1,
            {},
            snapshot_policy_graph(wrapper, "blue_agent_0"),
        )

        connection = next(
            item
            for item in trace["signals"]
            if item["signal_type"] == "suspicious_process"
        )
        self.assertEqual(connection["provenance"], "unknown")
        evidence = tracker.evidence_for_target("blue_agent_0", 1, "host-a")
        self.assertEqual(evidence["evidence_level"], "insufficient")
        self.assertEqual(evidence["reason"], "unknown_provenance")

    def test_persistent_signal_ages_without_refresh(self):
        graph = FakeGraph()
        wrapper = FakeGraphWrapper(graph)
        tracker = PolicyGraphTracker()
        tracker.update(
            "blue_agent_0", 0, {}, snapshot_policy_graph(wrapper, "blue_agent_0")
        )
        graph.add_file("host-a", "/tmp", "cmd.exe")
        tracker.update(
            "blue_agent_0",
            1,
            {"host-a": {"Files": [{"File Name": "cmd.exe"}]}},
            snapshot_policy_graph(wrapper, "blue_agent_0"),
        )

        age_ten = tracker.evidence_for_target("blue_agent_0", 11, "host-a")
        age_eleven = tracker.evidence_for_target("blue_agent_0", 12, "host-a")

        self.assertEqual(age_ten["evidence_level"], "medium")
        self.assertEqual(age_eleven["evidence_level"], "insufficient")
        self.assertEqual(age_eleven["reason"], "graph_signal_age_exceeds_10")

    def test_low_risk_and_duration_wait_ticks_still_advance_age(self):
        graph = FakeGraph()
        wrapper = FakeGraphWrapper(graph)
        tracker = PolicyGraphTracker()
        tracker.update(
            "blue_agent_0", 0, {}, snapshot_policy_graph(wrapper, "blue_agent_0")
        )
        graph.add_file("host-a", "/tmp", "cmd.exe")
        snapshot = snapshot_policy_graph(wrapper, "blue_agent_0")
        tracker.update(
            "blue_agent_0",
            1,
            {"host-a": {"Files": [{"File Name": "cmd.exe"}]}},
            snapshot,
        )

        low_risk_tick = tracker.update("blue_agent_0", 2, {}, snapshot)
        duration_wait_tick = tracker.update("blue_agent_0", 3, {}, snapshot)

        signal_at_two = next(
            item
            for item in low_risk_tick["signals"]
            if item["signal_type"] == "suspicious_file"
        )
        signal_at_three = next(
            item
            for item in duration_wait_tick["signals"]
            if item["signal_type"] == "suspicious_file"
        )
        self.assertEqual(signal_at_two["age"], 1)
        self.assertEqual(signal_at_three["age"], 2)
        self.assertEqual(signal_at_three["last_seen"], 1)

    def test_reappearing_signal_refreshes_only_with_raw_confirmation(self):
        graph = FakeGraph()
        wrapper = FakeGraphWrapper(graph)
        tracker = PolicyGraphTracker()
        tracker.update(
            "blue_agent_0", 0, {}, snapshot_policy_graph(wrapper, "blue_agent_0")
        )
        graph.add_file("host-a", "/tmp", "cmd.exe")
        snapshot = snapshot_policy_graph(wrapper, "blue_agent_0")
        tracker.update(
            "blue_agent_0",
            1,
            {"host-a": {"Files": [{"File Name": "cmd.exe"}]}},
            snapshot,
        )
        tracker.update(
            "blue_agent_0",
            2,
            {},
            {"available": True, "signals": snapshot["signals"][:1]},
        )
        refreshed = tracker.update(
            "blue_agent_0",
            3,
            {"host-a": {"Files": [{"File Name": "cmd.exe"}]}},
            snapshot,
        )

        file_signal = next(
            item
            for item in refreshed["signals"]
            if item["signal_type"] == "suspicious_file"
        )
        self.assertEqual(file_signal["first_seen"], 1)
        self.assertEqual(file_signal["last_seen"], 3)
        self.assertEqual(file_signal["local_signal_count"], 2)

    def test_scanned_only_is_insufficient(self):
        tracker = PolicyGraphTracker()
        tracker.update(
            "blue_agent_0",
            0,
            {},
            {"available": True, "signals": []},
        )
        tracker.update(
            "blue_agent_0",
            1,
            {"host-a": {"System info": {"Hostname": "host-a"}}},
            {
                "available": True,
                "signals": [
                    {
                        "signal_id": "scan:host-a",
                        "target": "host-a",
                        "signal_type": "scanned",
                        "topology_only": False,
                        "fingerprint": "scan-1",
                    }
                ],
            },
        )

        evidence = tracker.evidence_for_target("blue_agent_0", 1, "host-a")
        self.assertEqual(evidence["evidence_level"], "insufficient")
        self.assertEqual(evidence["reason"], "scanned_only")

    def test_remote_and_topology_are_not_medium(self):
        graph = FakeGraph()
        wrapper = FakeGraphWrapper(graph)
        tracker = PolicyGraphTracker()
        remote_message = [[1, 0, 0, 0, 0, 0, 1, 0], [], [], []]
        tracker.update(
            "blue_agent_0",
            0,
            {"message": remote_message},
            snapshot_policy_graph(wrapper, "blue_agent_0"),
        )

        evidence = tracker.evidence_for_target("blue_agent_0", 0, "host-a")
        self.assertEqual(evidence["evidence_level"], "insufficient")
        self.assertIn(evidence["reason"], {"remote_only", "topology_only"})
        self.assertGreater(evidence["remote_signal_count"], 0)

    def test_snapshot_does_not_write_to_graph(self):
        graph = FakeGraph()
        wrapper = FakeGraphWrapper(graph)
        before = dict(vars(graph))

        snapshot = snapshot_policy_graph(wrapper, "blue_agent_0")

        self.assertTrue(snapshot["available"])
        self.assertEqual(set(vars(graph)), set(before))
        self.assertEqual(graph.transient_edges, before["transient_edges"])

    def test_update_keeps_full_trace_and_age_does_not_create_graph_event(self):
        graph = FakeGraph()
        graph.add_file("host-a", "/tmp", "cmd.exe")
        wrapper = FakeGraphWrapper(graph)
        tracker = PolicyGraphTracker()

        initial = tracker.update(
            "blue_agent_0",
            0,
            {"host-a": {"Files": [{"File Name": "cmd.exe"}]}},
            snapshot_policy_graph(wrapper, "blue_agent_0"),
        )
        baseline = tracker.consume_persistence_event("blue_agent_0")
        aged = tracker.update(
            "blue_agent_0",
            5,
            {},
            snapshot_policy_graph(wrapper, "blue_agent_0"),
        )

        self.assertGreater(len(initial["signals"]), 0)
        self.assertEqual(len(initial["signals"]), len(aged["signals"]))
        self.assertEqual(baseline["event_type"], "baseline")
        self.assertEqual(
            baseline["graph_state_id"],
            policy_graph_state_id(initial),
        )
        self.assertEqual(
            policy_graph_state_id(initial),
            policy_graph_state_id(aged),
        )
        self.assertIsNone(
            tracker.consume_persistence_event("blue_agent_0")
        )
        self.assertGreater(
            max(signal["age"] for signal in aged["signals"]),
            0,
        )

    def test_baseline_and_delta_reconstruct_persistent_tracker_state(self):
        graph = FakeGraph()
        wrapper = FakeGraphWrapper(graph)
        tracker = PolicyGraphTracker()
        initial = tracker.update(
            "blue_agent_0",
            0,
            {},
            snapshot_policy_graph(wrapper, "blue_agent_0"),
        )
        baseline = tracker.consume_persistence_event("blue_agent_0")

        graph.add_file("host-a", "/tmp", "cmd.exe")
        changed = tracker.update(
            "blue_agent_0",
            1,
            {"host-a": {"Files": [{"File Name": "cmd.exe"}]}},
            snapshot_policy_graph(wrapper, "blue_agent_0"),
        )
        delta = tracker.consume_persistence_event("blue_agent_0")

        self.assertEqual(baseline["event_type"], "baseline")
        self.assertEqual(delta["event_type"], "delta")
        self.assertEqual(
            delta["base_graph_state_id"],
            baseline["graph_state_id"],
        )
        self.assertEqual(len(delta["changed_signals"]), 1)
        self.assertEqual(
            delta["changed_signals"][0]["signal_type"],
            "suspicious_file",
        )

        reconstructed = {
            signal["signal_id"]: signal
            for signal in baseline["signals"]
        }
        reconstructed.update({
            signal["signal_id"]: signal
            for signal in delta["changed_signals"]
        })
        persistent_fields = tuple(reconstructed[next(iter(reconstructed))])
        expected = {
            signal["signal_id"]: {
                field: signal.get(field)
                for field in persistent_fields
            }
            for signal in changed["signals"]
        }
        self.assertEqual(reconstructed, expected)
        self.assertEqual(
            delta["graph_state_id"],
            policy_graph_state_id(changed),
        )

    def test_availability_transitions_and_baseline_are_recorded_once(self):
        tracker = PolicyGraphTracker()
        unavailable = tracker.update(
            "blue_agent_0",
            0,
            {},
            {
                "available": False,
                "unavailable_reason": "graph_missing",
                "signals": [],
            },
        )
        first_event = tracker.consume_persistence_event("blue_agent_0")
        available = tracker.update(
            "blue_agent_0",
            1,
            {},
            {"available": True, "unavailable_reason": None, "signals": []},
        )
        baseline = tracker.consume_persistence_event("blue_agent_0")
        tracker.update(
            "blue_agent_0",
            2,
            {},
            {
                "available": False,
                "unavailable_reason": "temporary_failure",
                "signals": [],
            },
        )
        unavailable_delta = tracker.consume_persistence_event("blue_agent_0")
        tracker.update(
            "blue_agent_0",
            3,
            {},
            {"available": True, "unavailable_reason": None, "signals": []},
        )
        available_delta = tracker.consume_persistence_event("blue_agent_0")

        self.assertFalse(unavailable["available"])
        self.assertEqual(first_event["event_type"], "availability")
        self.assertFalse(first_event["available"])
        self.assertTrue(available["available"])
        self.assertEqual(baseline["event_type"], "baseline")
        self.assertEqual(unavailable_delta["event_type"], "delta")
        self.assertFalse(unavailable_delta["available"])
        self.assertEqual(available_delta["event_type"], "delta")
        self.assertTrue(available_delta["available"])
        self.assertEqual(available_delta["changed_signals"], [])


class RemoveShadowRuleTests(unittest.TestCase):
    def test_all_four_rules_approve_at_inclusive_boundaries(self):
        shadow = build_graph_remove_shadow(
            action=Remove("host-a"),
            policy_metadata=available_probability_metadata(),
            tracker=MediumTracker(),
            agent_name="blue_agent_0",
            step_idx=5,
        )

        self.assertEqual(shadow["conditional_threshold"], 0.25)
        for rule in shadow["rules"].values():
            self.assertEqual(rule["status"], "approve")
            self.assertTrue(rule["would_approve"])

    def test_non_remove_is_not_applicable(self):
        shadow = build_graph_remove_shadow(
            action=Analyse("host-a"),
            policy_metadata={"remove_probability_status": "not_applicable"},
            tracker=MediumTracker(),
            agent_name="blue_agent_0",
            step_idx=0,
        )

        self.assertEqual(shadow["status"], "not_applicable")
        self.assertTrue(
            all(
                rule["status"] == "not_applicable"
                for rule in shadow["rules"].values()
            )
        )

    def test_probability_unavailable_makes_rules_unknown(self):
        shadow = build_graph_remove_shadow(
            action=Remove("host-a"),
            policy_metadata={
                "remove_probability_status": "unavailable",
                "remove_probability_unavailable_reason": "not_same_forward",
            },
            tracker=MediumTracker(),
            agent_name="blue_agent_0",
            step_idx=0,
        )

        self.assertEqual(shadow["status"], "unknown")
        self.assertTrue(
            all(rule["status"] == "unknown" for rule in shadow["rules"].values())
        )

    def test_summary_handles_new_and_legacy_records(self):
        shadow = build_graph_remove_shadow(
            action=Remove("host-a"),
            policy_metadata=available_probability_metadata(),
            tracker=MediumTracker(),
            agent_name="blue_agent_0",
            step_idx=0,
        )
        summary = summarize_shadow_records(
            [
                {"proposed_action_text": "Remove host:host-a", "graph_remove_shadow": shadow},
                {"proposed_action_text": "Remove host:host-b"},
                {"proposed_action_text": "Analyse host:host-a"},
            ]
        )

        self.assertEqual(summary["remove_records"], 2)
        self.assertEqual(summary["legacy_unavailable_records"], 1)
        self.assertEqual(summary["not_applicable_records"], 1)
        self.assertEqual(summary["rules"]["combined_rule"]["approve_count"], 1)
        self.assertEqual(summary["rules"]["combined_rule"]["unknown_count"], 1)


class RemoveRetargetCandidateTests(unittest.TestCase):
    def test_precomputed_impact_pool_is_deterministic_top_three(self):
        pool = build_remove_retarget_candidate_pool(
            action=Remove("host-original"),
            policy_metadata=retarget_policy_metadata(),
            structured_local_events=[
                local_event("host-a", compromise="admin", age=2),
                local_event("host-b", stage="installation", age=0),
                local_event("host-c", stage="exploitation", age=1),
                local_event("host-d", stage="command_and_control", age=0),
            ],
            graph_trace=None,
        )

        self.assertEqual(len(pool), 3)
        self.assertEqual(
            [candidate["hostname"] for candidate in pool],
            ["host-a", "host-b", "host-d"],
        )

    def test_eligible_context_filters_and_stably_orders_trusted_candidates(self):
        context = build_remove_retarget_context(
            action=Remove("host-original"),
            remove_evidence_gate={
                "evidence_level": "insufficient",
                "decision": "revise",
                "reason": "remove_target_not_matched_to_affected_hosts",
            },
            policy_metadata=retarget_policy_metadata(),
            structured_local_events=[
                local_event("host-b", stage="exploitation", age=0),
                local_event("host-a", compromise="admin", age=2),
                local_event("host-missing", compromise="admin", age=0),
            ],
            graph_trace={
                "available": True,
                "signals": [
                    graph_signal("host-a", age=1),
                    graph_signal("host-c", age=10),
                    graph_signal("host-d", age=11),
                    graph_signal("host-e", provenance="remote"),
                    graph_signal("host-f", topology_only=True),
                    graph_signal("host-g", signal_type="scanned"),
                ],
            },
        )

        self.assertTrue(context["remove_retarget_eligible"])
        self.assertTrue(context["remove_type_support_passed"])
        candidates = context["remove_retarget_candidates"]
        self.assertEqual(
            [candidate["hostname"] for candidate in candidates],
            ["host-a", "host-b", "host-c"],
        )
        self.assertEqual(candidates[0]["evidence_level"], "strong")
        self.assertEqual(
            candidates[0]["source"],
            "structured_local_events+trusted_policy_graph",
        )
        self.assertEqual(candidates[2]["age"], 10)

    def test_retarget_requires_same_target_and_trusted_type_support(self):
        mismatched = retarget_policy_metadata()
        mismatched["remove_target"] = "different-host"
        mismatch_context = build_remove_retarget_context(
            action=Remove("host-original"),
            remove_evidence_gate={
                "evidence_level": "insufficient",
                "decision": "revise",
            },
            policy_metadata=mismatched,
            structured_local_events=[local_event("host-a", compromise="user")],
            graph_trace=None,
        )
        unavailable = retarget_policy_metadata()
        unavailable["policy_metadata_source"] = "copied_from_prior_forward"
        unavailable_context = build_remove_retarget_context(
            action=Remove("host-original"),
            remove_evidence_gate={
                "evidence_level": "insufficient",
                "decision": "revise",
            },
            policy_metadata=unavailable,
            structured_local_events=[local_event("host-a", compromise="user")],
            graph_trace=None,
        )
        no_candidate_context = build_remove_retarget_context(
            action=Remove("host-original"),
            remove_evidence_gate={
                "evidence_level": "insufficient",
                "decision": "revise",
            },
            policy_metadata=retarget_policy_metadata(),
            structured_local_events=[],
            graph_trace={"available": True, "signals": []},
        )

        self.assertFalse(mismatch_context["remove_retarget_eligible"])
        self.assertEqual(
            mismatch_context["remove_retarget_reason"],
            "policy_remove_target_mismatch",
        )
        self.assertFalse(unavailable_context["remove_retarget_eligible"])
        self.assertEqual(
            unavailable_context["remove_retarget_reason"],
            "remove_type_support_unavailable",
        )
        self.assertFalse(no_candidate_context["remove_retarget_eligible"])
        self.assertEqual(
            no_candidate_context["remove_retarget_reason"],
            "no_trusted_remove_candidate",
        )

    def test_policy_candidates_require_passing_remove_type_support(self):
        metadata = policy_support_metadata()
        metadata["remove_type_rank"] = 3

        candidates = build_remove_policy_supported_candidate_pool(
            action=Remove("host-original"),
            policy_metadata=metadata,
        )

        self.assertEqual(candidates, [])

        metadata = policy_support_metadata()
        metadata["policy_metadata_source"] = "different_forward"
        candidates = build_remove_policy_supported_candidate_pool(
            action=Remove("host-original"),
            policy_metadata=metadata,
        )

        self.assertEqual(candidates, [])

    def test_policy_candidate_boundaries_and_stable_top_three(self):
        candidates = build_remove_policy_supported_candidate_pool(
            action=Remove("host-original"),
            policy_metadata=policy_support_metadata(),
        )

        self.assertEqual(
            [candidate["hostname"] for candidate in candidates],
            ["host-a", "host-b", "host-c"],
        )
        self.assertEqual(len(candidates), 3)
        self.assertNotIn("host-original", {item["hostname"] for item in candidates})
        self.assertNotIn("rank-six", {item["hostname"] for item in candidates})
        self.assertNotIn("below-relative", {item["hostname"] for item in candidates})
        boundary = next(item for item in candidates if item["hostname"] == "host-c")
        self.assertEqual(boundary["remove_target_rank"], 5)
        self.assertEqual(boundary["relative_remove_target_prob"], 0.60)
        self.assertEqual(boundary["candidate_basis"], "ppo_policy_support")
        self.assertEqual(boundary["evidence_level"], "low")

    def test_trusted_candidates_prevent_policy_candidate_mixing(self):
        metadata = policy_support_metadata()
        trusted = build_remove_retarget_candidate_pool(
            action=Remove("host-original"),
            policy_metadata=metadata,
            structured_local_events=[local_event("host-b", compromise="admin")],
            graph_trace=None,
        )
        policy = build_remove_policy_supported_candidate_pool(
            action=Remove("host-original"),
            policy_metadata=metadata,
        )

        context = build_remove_retarget_context(
            action=Remove("host-original"),
            remove_evidence_gate={
                "evidence_level": "insufficient",
                "decision": "revise",
            },
            policy_metadata=metadata,
            structured_local_events=[],
            graph_trace=None,
            precomputed_candidates=trusted,
            precomputed_policy_candidates=policy,
        )

        self.assertEqual(context["mode"], "remove_retarget")
        self.assertEqual(context["remove_retarget_basis"], "trusted_evidence")
        self.assertEqual(context["policy_supported_candidate_count"], 0)
        self.assertTrue(
            all(
                item["candidate_basis"] == "trusted_evidence"
                for item in context["remove_retarget_candidates"]
            )
        )

    def test_policy_context_activates_only_after_insufficient_revise(self):
        metadata = policy_support_metadata()
        candidates = build_remove_policy_supported_candidate_pool(
            action=Remove("host-original"),
            policy_metadata=metadata,
        )
        context = build_remove_retarget_context(
            action=Remove("host-original"),
            remove_evidence_gate={
                "evidence_level": "insufficient",
                "decision": "revise",
            },
            policy_metadata=metadata,
            structured_local_events=[],
            graph_trace=None,
            precomputed_candidates=[],
            precomputed_policy_candidates=candidates,
        )

        self.assertTrue(context["remove_retarget_eligible"])
        self.assertEqual(context["mode"], "remove_policy_retarget")
        self.assertEqual(context["remove_retarget_basis"], "ppo_policy_support")
        self.assertEqual(context["policy_supported_candidate_count"], 3)


class MediumTracker:
    def evidence_for_target(self, _agent_name, _step_idx, target):
        return {
            "available": True,
            "unavailable_reason": None,
            "target": target,
            "evidence_level": "medium",
            "reason": "trusted_local_exact_target_signal",
            "local_signal_count": 1,
            "remote_signal_count": 0,
            "max_age": 0,
            "topology_only": False,
            "signals": [],
        }


def available_probability_metadata():
    return {
        "remove_probability_status": "available",
        "remove_probability_unavailable_reason": None,
        "remove_target": "host-a",
        "remove_type_prob": 0.8,
        "target_given_remove_prob": 0.25,
        "relative_remove_target_prob": 0.50,
        "remove_target_rank": 3,
        "valid_remove_action_count": 4,
    }


def retarget_policy_metadata():
    target_probabilities = {
        "host-original": 0.10,
        "host-a": 0.10,
        "host-b": 0.20,
        "host-c": 0.25,
        "host-d": 0.10,
        "host-e": 0.10,
        "host-f": 0.10,
        "host-g": 0.05,
    }
    return {
        "policy_metadata_available": True,
        "policy_metadata_source": POLICY_METADATA_SOURCE,
        "policy_metadata_instrumentation": POLICY_METADATA_INSTRUMENTATION,
        "remove_probability_status": "available",
        "remove_target": "host-original",
        "remove_type_prob": 0.40,
        "top1_host_action_type_prob": 0.50,
        "remove_type_relative_prob": 0.80,
        "remove_type_rank": 2,
        "remove_type_support_available": True,
        "remove_type_support_passed": True,
        "remove_target_support": [
            {
                "hostname": hostname,
                "target_given_remove_prob": probability,
                "relative_remove_target_prob": probability / 0.25,
                "remove_target_rank": rank,
            }
            for rank, (hostname, probability) in enumerate(
                sorted(
                    target_probabilities.items(),
                    key=lambda item: (-item[1], item[0]),
                ),
                start=1,
            )
        ],
    }


def policy_support_metadata():
    metadata = retarget_policy_metadata()
    metadata["remove_target_support"] = [
        {
            "hostname": "host-c",
            "target_given_remove_prob": 0.10,
            "relative_remove_target_prob": 0.60,
            "remove_target_rank": 5,
        },
        {
            "hostname": "host-a",
            "target_given_remove_prob": 0.30,
            "relative_remove_target_prob": 1.0,
            "remove_target_rank": 1,
        },
        {
            "hostname": "host-b",
            "target_given_remove_prob": 0.20,
            "relative_remove_target_prob": 0.80,
            "remove_target_rank": 2,
        },
        {
            "hostname": "host-d",
            "target_given_remove_prob": 0.12,
            "relative_remove_target_prob": 0.70,
            "remove_target_rank": 6,
        },
        {
            "hostname": "host-original",
            "target_given_remove_prob": 0.01,
            "relative_remove_target_prob": 0.60,
            "remove_target_rank": 5,
        },
        {
            "hostname": "rank-six",
            "target_given_remove_prob": 0.05,
            "relative_remove_target_prob": 0.80,
            "remove_target_rank": 6,
        },
        {
            "hostname": "below-relative",
            "target_given_remove_prob": 0.05,
            "relative_remove_target_prob": 0.599,
            "remove_target_rank": 3,
        },
    ]
    return metadata


def local_event(hostname, *, stage="unknown", compromise="unknown", age=0):
    return {
        "host": hostname,
        "confidence_cap": 60,
        "suggested_stage": stage,
        "local_compromise_level": compromise,
        "age_steps": age,
        "event_type": "constructed",
        "source_field": "constructed",
    }


def graph_signal(
    hostname,
    *,
    age=0,
    provenance="trusted_local",
    topology_only=False,
    signal_type="suspicious_file",
):
    return {
        "target": hostname,
        "age": age,
        "provenance": provenance,
        "topology_only": topology_only,
        "signal_type": signal_type,
        "local_signal_count": 1 if provenance == "trusted_local" else 0,
    }


class FakeNodeTracker:
    def __init__(self):
        self.inv_mapping = {0: "host-a"}


class SystemNode:
    def __init__(self):
        self.feats = {"server": 1.0}


class FileNode:
    def __init__(self):
        self.feats = {"is_new": 1.0}


class ConnectionNode:
    def __init__(self):
        self.feats = {
            "is_default": 0.0,
            "is_decoy": 0.0,
            "is_ephemeral": 1.0,
        }


class FakeGraph:
    def __init__(self):
        self.nids = FakeNodeTracker()
        self.nodes = {0: SystemNode()}
        self.transient_edges = [[], []]
        self.permenant_edges = [[], []]
        self.subnet_connectivity = [[], []]
        self.host_to_sussy = {}

    def add_file(self, host, path, filename):
        node_id = max(self.nodes) + 1
        self.nids.inv_mapping[node_id] = f"{host}:{path}\\{filename}"
        self.nodes[node_id] = FileNode()
        self.transient_edges[0].extend([0, node_id])
        self.transient_edges[1].extend([node_id, 0])

    def add_connection(self, host, port, *, suspicious):
        node_id = max(self.nodes) + 1
        self.nids.inv_mapping[node_id] = f"{host}:{port}"
        self.nodes[node_id] = ConnectionNode()
        self.transient_edges[0].append(node_id)
        self.transient_edges[1].append(0)
        if suspicious:
            self.host_to_sussy[0] = [node_id]


class FakeGraphWrapper:
    def __init__(self, graph):
        self.graphs = {"blue_agent_0": graph}


class Remove:
    def __init__(self, hostname):
        self.hostname = hostname


class Analyse:
    def __init__(self, hostname):
        self.hostname = hostname


if __name__ == "__main__":
    unittest.main()
