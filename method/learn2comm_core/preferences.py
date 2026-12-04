"""Portable preference assembly adapted from fit_coupled_sender.
Retention eligibility and primary utilities must come from actual U2 feedback.
"""
from collections import Counter

def build_batch_preferences(feedback, requests, responses, scored_by_candidate, selected_source_ids, episode):
    if feedback["status"] != "complete" or feedback["parent_repeat_differences"] != 0:
        raise ValueError("Completed feedback with an exact parent repeat is required")
    if feedback.get("all_actual_U2_endpoints_validated") is not True or feedback.get("coupled_reader") is not True:
        raise ValueError("Use real coupled two-generation learning feedback")
    if not feedback["preference_pair_eligible"]:
        return [], {"eligible": False, "pairs": 0, "excluded": {}}
    winner = feedback["preference"]["winner"];loser = feedback["preference"]["loser"]
    if {winner, loser} != {"teaching0", "teaching1"}:
        raise ValueError("Expected two matched candidates")
    primary = feedback["primary"]
    if not (primary["theta2_"+winner] > primary["parent"] and primary["theta2_"+winner] > primary["theta2_"+loser]):
        raise ValueError("Winner must improve on parent and rejected candidate")
    selected = set(selected_source_ids)
    if len(selected) != len(selected_source_ids) or not selected:
        raise ValueError("Distinct selected sources required")
    by = {r["request_id"]: r for r in responses}
    if len(by) != len(responses) or len(requests) != 2*len(selected) or set(by) != {r["request_id"] for r in requests}:
        raise ValueError("Exactly two matched responses per source required")
    grouped = {c:{} for c in ("teaching0", "teaching1")}
    for request in requests:
        response = by[request["request_id"]]
        if response["model_generated"] is not True or response["prompt"] != request["prompt"] or response["source_id"] != request["source_id"]:
            raise ValueError("Response does not match actual request")
        if request["private_learning_inputs_supplied"] is not False or request["future_tasks_supplied"] is not False:
            raise ValueError("Private learning or future tasks supplied to teacher")
        group = grouped[request["candidate_id"]]
        if request["source_id"] in group:raise ValueError("Duplicate candidate/source")
        group[request["source_id"]] = (request,response)
    if any(set(g) != selected for g in grouped.values()):
        raise ValueError("Candidates must share selected sources")
    support = {r["source_id"] for r in scored_by_candidate[winner] if r["task_correct"] and r.get("finish_reason") == "stop"}
    rows=[];excluded=Counter()
    for sid in selected_source_ids:
        if sid not in support:
            excluded["no_verified_preferred_receiver_program"] += 1;continue
        cr,c = grouped[winner][sid];rr,r = grouped[loser][sid]
        if cr["prompt"] != rr["prompt"]:raise ValueError("Matched prompt required")
        if c["text"] == r["text"]:excluded["identical_text"] += 1;continue
        if c["finish_reason"] != "stop" or "</answer>" not in c["text"]:
            excluded["preferred_incomplete"] += 1;continue
        if not c["text"].strip() or not r["text"].strip():
            excluded["empty"] += 1;continue
        rows.append(dict(prompt=cr["prompt"],chosen=c["text"],rejected=r["text"],
            source_id=sid,episode=episode,reward_horizon="U2",chosen_variant=winner,rejected_variant=loser,
            independent_utility_observation=episode,verified_preferred_support=True,
            preferred_receiver_program_from_actual_four_samples=True,
            this_gate_is_not_full_semantic_verification=True,
            credit_assignment="Shared actual whole-batch parameter learning outcome;not per-message causality",
            actual_reward_primary_gap=primary["theta2_"+winner]-primary["theta2_"+loser]))
    return rows,dict(eligible=True,pairs=len(rows),excluded=dict(excluded))
