"""Consistency reports should count the verdicts left by the judge."""

from unittest.mock import patch

import pytest

from prompt_prix.battery import GridDisplayMode, RunStatus
from prompt_prix.benchmarks.base import BenchmarkCase
from prompt_prix.cli import _export_consistency
from prompt_prix.consistency import ConsistencyRunner, ConsistencyStatus


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "verdicts, status, display",
    [
        ([True, True], ConsistencyStatus.CONSISTENT_PASS, "✓"),
        ([False, False], ConsistencyStatus.CONSISTENT_FAIL, "❌"),
        ([None, None], ConsistencyStatus.CONSISTENT_FAIL, "⚠"),
        ([True, False, None], ConsistencyStatus.INCONSISTENT, "🟣 1/3 ⚠1"),
    ],
)
async def test_judged_counts_match_final_results(verdicts, status, display):
    case = BenchmarkCase(id="color", user="Name a color.", pass_criteria="Names a color")
    runner = ConsistencyRunner([case], ["model"], runs=len(verdicts), judge_model="judge")

    async def stream(**kwargs):
        yield "Blue"

    outcomes = [
        RuntimeError("Judge unavailable") if verdict is None
        else {"pass": verdict, "reason": "Test verdict"}
        for verdict in verdicts
    ]
    with (
        patch("prompt_prix.consistency.complete"),
        patch("prompt_prix.react.dispatch.complete_stream", stream),
        patch("prompt_prix.consistency.judge", side_effect=outcomes),
    ):
        async for state in runner.run():
            pass

    assert state.judge_completed == state.judge_total == len(verdicts)
    agg = state.get_aggregate("color", "model")
    assert (agg.passes, agg.errors) == (verdicts.count(True), verdicts.count(None))
    assert agg.status == status
    assert agg.pass_rate_display == f"{verdicts.count(True)}/{len(verdicts)}"
    assert agg.get_display(GridDisplayMode.SYMBOLS) == display

    cell = _export_consistency(state)["aggregates"][0]
    statuses = [run["status"] for run in cell["results"]]
    assert cell["status"] == status.value
    assert cell["total"] == len(statuses) == len(verdicts)
    assert cell["passes"] == statuses.count(RunStatus.COMPLETED.value)
    assert agg.errors == statuses.count(RunStatus.ERROR.value)
