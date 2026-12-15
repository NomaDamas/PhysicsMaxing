# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""A DexBench task's terms as Arena's ``TaskTerminationCfg``, scored as Isaac Lab termination terms."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

from isaaclab.managers import TerminationTermCfg

from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.progress_tracking.progress_tracking_utils import Predicate, PredicateSequences
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg

SUCCESS_CRITERIA_NAME = "success"


def task_termination_cfg(
    timeout_s: float | None,
    terms: object,
    partial_credit: Sequence[Predicate] | PredicateSequences | None = None,
    partial_credit_name: str = "partial_credit",
    partial_credit_description: str | None = None,
    *,
    partial_credit_criteria: Sequence[CompletionCriteria] = (),
) -> TaskTerminationCfg:
    """``terms`` (a configclass with ``success`` and failure fields) as Arena's ``TaskTerminationCfg``."""
    if partial_credit and partial_credit_criteria:
        raise ValueError("Choose a partial-credit chain or explicit partial-credit criteria")
    by_name = {field.name: getattr(terms, field.name) for field in dataclasses.fields(terms)}
    success = by_name.pop(SUCCESS_CRITERIA_NAME)
    assert isinstance(success, TerminationTermCfg), "a DexBench task needs one success term"
    failures = {name: term for name, term in by_name.items() if term is not None}
    criteria = [
        CompletionCriteria(
            name=SUCCESS_CRITERIA_NAME,
            predicate_sequence=[success],
            score=0.0 if partial_credit or partial_credit_criteria else 1.0,
            parent_subtask_idx=0,
        )
    ]
    desired: list[bool | None] = [True]
    if partial_credit:
        if isinstance(partial_credit, dict):
            sequences = {"predicate_sequences": partial_credit}
        else:
            chain = list(partial_credit)
            if chain[-1] is not success:
                chain.append(success)
            sequences = {"logical": "any", "predicate_sequences": {"default_sequence": chain, "accepted": [success]}}
        criteria.append(
            CompletionCriteria(
                name=partial_credit_name,
                description=partial_credit_description,
                parent_subtask_idx=1,
                **sequences,
            )
        )
    criteria.extend(dataclasses.replace(c, parent_subtask_idx=1) for c in partial_credit_criteria)
    if len(criteria) > 1:
        desired.append(None)
    return TaskTerminationCfg(
        timeout_s=timeout_s, success=criteria, failures=failures, desired_subtask_success_state=desired
    )


def placement_progress(
    name: str, handling: list[Predicate], accepted: Predicate, *, description: str | None = None,
) -> CompletionCriteria:
    """An object's ordered handling stages or its judge's acceptance, whichever has earned more."""
    return CompletionCriteria(
        name=name, description=description, logical="any",
        predicate_sequences={"handling": [*handling, accepted], "placement": [accepted]},
    )


def composed_success_term(env_cfg) -> TerminationTermCfg:
    """The task's success predicate in an env cfg Arena composed from :func:`task_termination_cfg`."""
    criteria = {criteria.name: criteria for criteria in env_cfg.task_progress.success_criteria}
    return criteria[SUCCESS_CRITERIA_NAME].predicate_sequence[0]


def best_candidate_progress(name: str, description: str, stages_by_candidate: dict[str, list[Predicate]]):
    """Score the furthest single candidate, with full credit on that candidate's official acceptance step."""
    sequences = {}
    for candidate, stages in stages_by_candidate.items():
        sequences[candidate] = stages
        sequences[f"{candidate}_accepted"] = [stages[-1]]
    return CompletionCriteria(name=name, description=description, predicate_sequences=sequences, logical="any")
