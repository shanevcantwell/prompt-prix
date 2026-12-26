"""
ConsistencyRunner - Multi-run variance testing for model reliability.

Runs the same tests N times with different seeds to identify models
that produce inconsistent results. Extends Battery functionality
without modifying BatteryRunner.

Usage:
    runner = ConsistencyRunner(tests, models, runs=5, ...)
    async for state in runner.run():
        grid = state.to_grid()
"""

import asyncio
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import AsyncGenerator, Optional, TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from prompt_prix.battery import (
    BatteryWorkItem,
    RunStatus,
    RunResult,
    GridDisplayMode,
    validate_response,
    is_retryable_error,
    CancelledError,
)
from prompt_prix.react.dispatch import execute_test_case, ReactLoopIncomplete
from prompt_prix.mcp.tools.complete import complete
from prompt_prix.mcp.tools.judge import judge
from prompt_prix.semantic_validator import validate_response_semantic
from prompt_prix import state as app_state

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
    before_sleep_log,
)
from prompt_prix.config import get_retry_attempts, get_retry_min_wait, get_retry_max_wait
import logging

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from prompt_prix.benchmarks.base import BenchmarkCase


class ConsistencyStatus(str, Enum):
    """Aggregate status across multiple runs."""
    CONSISTENT_PASS = "consistent_pass"    # N/N passed
    CONSISTENT_FAIL = "consistent_fail"    # 0/N passed
    INCONSISTENT = "inconsistent"          # 1 to N-1 passed
    PENDING = "pending"                    # Not all runs complete


@dataclass
class CellAggregate:
    """Aggregated results for one (test, model) cell across N runs."""
    test_id: str
    model_id: str
    passes: int = 0
    errors: int = 0
    total: int = 0
    results: list[RunResult] = field(default_factory=list)

    @property
    def status(self) -> ConsistencyStatus:
        """Compute aggregate status from results."""
        if self.total == 0 or len(self.results) < self.total:
            return ConsistencyStatus.PENDING
        if self.passes == self.total:
            return ConsistencyStatus.CONSISTENT_PASS
        if self.passes == 0:
            return ConsistencyStatus.CONSISTENT_FAIL
        return ConsistencyStatus.INCONSISTENT

    @property
    def status_symbol(self) -> str:
        """UI symbol for aggregate status.

        For CONSISTENT_FAIL, distinguishes all-error (⚠) from semantic failures (❌).
        """
        status = self.status
        if status == ConsistencyStatus.CONSISTENT_PASS:
            return "✓"
        elif status == ConsistencyStatus.CONSISTENT_FAIL:
            if self.errors == self.total:
                return "⚠"
            return "❌"
        elif status == ConsistencyStatus.INCONSISTENT:
            return "🟣"
        else:
            return "⏳"

    @property
    def pass_rate_display(self) -> str:
        """Display string like '3/5' for tooltips."""
        return f"{self.passes}/{self.total}"

    @property
    def avg_latency_ms(self) -> Optional[float]:
        """Average latency across successful runs."""
        latencies = [r.latency_ms for r in self.results if r.latency_ms is not None]
        if not latencies:
            return None
        return sum(latencies) / len(latencies)

    def get_display(self, mode: GridDisplayMode) -> str:
        """Get display string for the specified mode."""
        if self.status == ConsistencyStatus.PENDING:
            completed = len(self.results)
            return f"⏳ {completed}/{self.total}"

        if mode == GridDisplayMode.LATENCY:
            avg = self.avg_latency_ms
            if avg is not None:
                return f"{avg / 1000:.1f}s"
            return "—"

        # Symbols mode
        if self.status == ConsistencyStatus.INCONSISTENT:
            base = f"🟣 {self.pass_rate_display}"
            if self.errors > 0:
                base += f" ⚠{self.errors}"
            return base

        if self.status == ConsistencyStatus.CONSISTENT_FAIL:
            if self.errors == self.total:
                return "⚠"
            elif self.errors > 0:
                return f"❌ ⚠{self.errors}"
            return "❌"

        return self.status_symbol


class ConsistencyRun(BaseModel):
    """
    State for a multi-run consistency test.

    Like BatteryRun but stores CellAggregate instead of RunResult.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    tests: list[str]
    models: list[str]
    runs_total: int = 1
    runs_completed: int = 0
    aggregates: dict[str, CellAggregate] = {}  # key = "{test_id}:{model_id}"

    # Phase tracking
    phase: str = "inference"
    judge_total: int = 0
    judge_completed: int = 0

    def get_key(self, test_id: str, model_id: str) -> str:
        """Generate key from test and model IDs."""
        return f"{test_id}:{model_id}"

    def get_aggregate(self, test_id: str, model_id: str) -> Optional[CellAggregate]:
        """Get aggregate for a specific cell."""
        return self.aggregates.get(self.get_key(test_id, model_id))

    def ensure_aggregate(self, test_id: str, model_id: str) -> CellAggregate:
        """Get or create aggregate for a cell."""
        key = self.get_key(test_id, model_id)
        if key not in self.aggregates:
            self.aggregates[key] = CellAggregate(
                test_id=test_id,
                model_id=model_id,
                total=self.runs_total
            )
        return self.aggregates[key]

    def add_result(self, result: RunResult) -> None:
        """Add a single run result to its aggregate."""
        agg = self.ensure_aggregate(result.test_id, result.model_id)
        agg.results.append(result)

        if result.status == RunStatus.COMPLETED:
            agg.passes += 1
        elif result.status == RunStatus.ERROR:
            agg.errors += 1
        # SEMANTIC_FAILURE counts as neither pass nor error

    def to_grid(self, display_mode: GridDisplayMode = GridDisplayMode.SYMBOLS) -> "pd.DataFrame":
        """Convert to pandas DataFrame for Gradio display."""
        import pandas as pd

        data = []
        for test_id in self.tests:
            row = {"Test": test_id}
            for model_id in self.models:
                agg = self.get_aggregate(test_id, model_id)
                if agg:
                    row[model_id] = agg.get_display(display_mode)
                else:
                    row[model_id] = "—"
            data.append(row)

        return pd.DataFrame(data)

    @property
    def completed_count(self) -> int:
        """Count of completed cells (all runs done)."""
        return sum(
            1 for agg in self.aggregates.values()
            if len(agg.results) >= agg.total
        )

    @property
    def total_count(self) -> int:
        """Total cells."""
        return len(self.tests) * len(self.models)

    @property
    def total_runs(self) -> int:
        """Total individual runs across all cells."""
        return self.total_count * self.runs_total

    @property
    def completed_runs(self) -> int:
        """Completed individual runs."""
        return sum(len(agg.results) for agg in self.aggregates.values())

    def recalculate_drift_threshold(self, new_threshold: float) -> None:
        """
        Re-evaluate pass/fail for all individual results based on new drift threshold.

        Recomputes aggregate pass counts after flipping statuses.
        """
        for agg in self.aggregates.values():
            for result in agg.results:
                if result.drift_score is None:
                    continue

                was_pass = result.status == RunStatus.COMPLETED
                is_drift_fail = (result.failure_reason or "").startswith("Drift")

                if new_threshold <= 0:
                    # Disabled — restore drift failures to pass
                    if result.status == RunStatus.SEMANTIC_FAILURE and is_drift_fail:
                        result.status = RunStatus.COMPLETED
                        result.failure_reason = None
                        agg.passes += 1
                elif result.drift_score > new_threshold:
                    if was_pass:
                        result.status = RunStatus.SEMANTIC_FAILURE
                        result.failure_reason = f"Drift {result.drift_score:.3f} exceeds threshold {new_threshold}"
                        agg.passes -= 1
                else:
                    if result.status == RunStatus.SEMANTIC_FAILURE and is_drift_fail:
                        result.status = RunStatus.COMPLETED
                        result.failure_reason = None
                        agg.passes += 1


class ConsistencyRunner:
    """
    Orchestrates multi-run consistency testing.

    Runs each (test, model) combination N times with different seeds,
    aggregating results to identify inconsistent models.
    """

    def __init__(
        self,
        tests: list["BenchmarkCase"],
        models: list[str],
        runs: int = 5,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout_seconds: int = 300,
        judge_model: Optional[str] = None,
        drift_threshold: float = 0.0,
    ):
        """
        Initialize consistency runner.

        Args:
            tests: List of BenchmarkCase objects
            models: List of model IDs
            runs: Number of runs per (test, model) cell
            temperature: Sampling temperature (default 0.0)
            max_tokens: Max tokens per response
            timeout_seconds: Timeout per request
            judge_model: Optional model for semantic evaluation
            drift_threshold: Cosine distance threshold for expected_response (0 = disabled)
        """
        self.tests = tests
        self.models = models
        self.runs = runs
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.judge_model = judge_model
        self.drift_threshold = drift_threshold

        # Generate seeds upfront for reproducibility
        self.seeds = [random.randint(0, 2**31 - 1) for _ in range(runs)]

        # Initialize state
        self.state = ConsistencyRun(
            tests=[t.id for t in tests],
            models=models,
            runs_total=runs
        )

    async def run(self) -> AsyncGenerator[ConsistencyRun, None]:
        """
        Execute all tests across all models with N runs each.

        When judge_model is set, uses pipelined execution: judge tasks are
        submitted eagerly as inference results complete.

        Yields state snapshots for UI updates.
        """
        if self.judge_model:
            async for state in self._execute_pipelined():
                yield state
        else:
            async for state in self._execute_inference_phase():
                yield state

        yield self.state

    async def _warmup_model(self, model_id: str) -> None:
        """
        Send a throwaway completion to ensure the model is loaded and ready.

        Absorbs JIT model load time so it doesn't pollute test latency
        measurements or cause instant-timeout ERRs during model loading.
        """
        logger.info(f"Warming up model: {model_id}")
        try:
            await complete(
                model_id,
                [{"role": "user", "content": "Respond with only 'pong'"}],
                max_tokens=8,
                temperature=0.0,
                timeout_seconds=self.timeout_seconds,
            )
            logger.info(f"Warmup complete: {model_id}")
        except Exception as e:
            logger.warning(f"Warmup failed for {model_id}: {e}")

    async def _execute_inference_phase(self) -> AsyncGenerator[ConsistencyRun, None]:
        """
        Execute all inference runs.

        Gated per-model: all runs for model A complete before model B starts.
        Each model batch begins with a warmup ping to absorb JIT load time.
        """
        yield self.state

        for model_id in self.models:
            if app_state.should_stop():
                break

            await self._warmup_model(model_id)

            model_items = [
                (test, model_id, run_idx, seed)
                for test in self.tests
                for run_idx, seed in enumerate(self.seeds)
            ]

            active_tasks: set[asyncio.Task] = set()
            for test, mid, run_idx, seed in model_items:
                if app_state.should_stop():
                    break
                task = asyncio.create_task(
                    self._execute_single_run(test, mid, run_idx, seed)
                )
                active_tasks.add(task)
                task.add_done_callback(active_tasks.discard)

            while active_tasks:
                done, _ = await asyncio.wait(
                    active_tasks,
                    timeout=0.2,
                    return_when=asyncio.FIRST_COMPLETED
                )

                for task in done:
                    try:
                        task.result()
                    except Exception:
                        pass

                yield self.state

                if app_state.should_stop():
                    for task in active_tasks:
                        task.cancel()
                    break

    async def _execute_pipelined(self) -> AsyncGenerator[ConsistencyRun, None]:
        """
        Pipelined execution: inference + eager judge submission.

        Gated per-model: all runs for model A complete before model B starts.
        Each model batch begins with a warmup ping. Judge tasks fire eagerly
        as inference results complete and drain after all inference finishes.
        """
        judge_tasks: set[asyncio.Task] = set()

        yield self.state

        for model_id in self.models:
            if app_state.should_stop():
                break

            await self._warmup_model(model_id)

            model_items = [
                (test, model_id, run_idx, seed)
                for test in self.tests
                for run_idx, seed in enumerate(self.seeds)
            ]

            inference_tasks: set[asyncio.Task] = set()
            for test, mid, run_idx, seed in model_items:
                if app_state.should_stop():
                    break
                task = asyncio.create_task(
                    self._inference_then_judge(test, mid, run_idx, seed, judge_tasks)
                )
                inference_tasks.add(task)

            while inference_tasks:
                all_current = frozenset(inference_tasks | judge_tasks)
                if not all_current:
                    break

                done, _ = await asyncio.wait(
                    all_current,
                    timeout=0.2,
                    return_when=asyncio.FIRST_COMPLETED
                )

                for t in done:
                    inference_tasks.discard(t)
                    judge_tasks.discard(t)
                    try:
                        t.result()
                    except Exception:
                        pass

                yield self.state

                if app_state.should_stop():
                    for t in (inference_tasks | judge_tasks):
                        t.cancel()
                    break

        # Drain remaining judge tasks after all inference is done
        if judge_tasks and not app_state.should_stop():
            self.state.phase = "judging"
            while judge_tasks:
                done, _ = await asyncio.wait(
                    judge_tasks,
                    timeout=0.2,
                    return_when=asyncio.FIRST_COMPLETED
                )

                for t in done:
                    judge_tasks.discard(t)
                    try:
                        t.result()
                    except Exception:
                        pass

                yield self.state

                if app_state.should_stop():
                    for t in judge_tasks:
                        t.cancel()
                    break

    async def _inference_then_judge(
        self,
        test: "BenchmarkCase",
        model_id: str,
        run_idx: int,
        seed: int,
        judge_tasks: set[asyncio.Task],
    ) -> None:
        """Run a single inference, then eagerly submit judge task if needed."""
        result = await self._execute_single_run(test, model_id, run_idx, seed)

        if (result
                and result.status == RunStatus.COMPLETED
                and self._needs_judging(result)):
            self.state.judge_total += 1
            task = asyncio.create_task(self._judge_single_result(result))
            judge_tasks.add(task)

    def _needs_judging(self, result: RunResult) -> bool:
        """Check if result needs judge evaluation."""
        test = next((t for t in self.tests if t.id == result.test_id), None)
        if not test:
            return False
        return bool(test.pass_criteria or test.fail_criteria)

    async def _judge_single_result(self, result: RunResult) -> None:
        """Judge a single result and update aggregate."""
        test = next((t for t in self.tests if t.id == result.test_id), None)
        if not test:
            return

        start_time = time.time()
        try:
            criteria = test.pass_criteria or f"Response must NOT: {test.fail_criteria}"
            judge_result = await judge(
                response=result.response,
                criteria=criteria,
                judge_model=self.judge_model,
            )
            judge_latency_ms = (time.time() - start_time) * 1000

            # Update result in place
            result.judge_latency_ms = judge_latency_ms
            result.judge_result = judge_result

            if not judge_result["pass"]:
                result.status = RunStatus.SEMANTIC_FAILURE
                result.failure_reason = judge_result["reason"]

        except Exception as e:
            result.error = f"Judge failed: {e}"
            result.status = RunStatus.ERROR
        finally:
            # Inference counted this run before the judge could change its status.
            agg = self.state.get_aggregate(result.test_id, result.model_id)
            if agg is not None:
                agg.passes = sum(r.status == RunStatus.COMPLETED for r in agg.results)
                agg.errors = sum(r.status == RunStatus.ERROR for r in agg.results)
            self.state.judge_completed += 1

    async def _execute_single_run(
        self,
        test: "BenchmarkCase",
        model_id: str,
        run_idx: int,
        seed: int
    ) -> Optional[RunResult]:
        """Execute a single test run via execute_test_case() dispatch.

        Mode-unaware: dispatch handles single-shot vs react internally.
        Returns the RunResult for pipelined judge submission.
        """

        @retry(
            stop=stop_after_attempt(get_retry_attempts()),
            wait=wait_exponential(multiplier=2, min=get_retry_min_wait(), max=get_retry_max_wait()),
            retry=retry_if_exception(is_retryable_error),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
        )
        async def dispatch_with_retry():
            if app_state.should_stop():
                raise CancelledError("Cancelled by user")

            case_result = await execute_test_case(
                test=test,
                model_id=model_id,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout_seconds=self.timeout_seconds,
                seed=seed,
            )
            validate_response(case_result.response)
            return case_result

        try:
            case_result = await dispatch_with_retry()
            response = case_result.response
            latency_ms = case_result.latency_ms
            react_trace = case_result.react_trace

            # Semantic validation
            is_valid, failure_reason = validate_response_semantic(
                test, response, model_id=model_id
            )

            if not is_valid:
                result = RunResult(
                    test_id=test.id,
                    model_id=model_id,
                    status=RunStatus.SEMANTIC_FAILURE,
                    response=response,
                    latency_ms=latency_ms,
                    failure_reason=failure_reason,
                    react_trace=react_trace,
                )
            else:
                # Drift validation (fast, inline — ~50ms via embedding)
                drift_score = None
                drift_target = test.expected_response
                if self.drift_threshold > 0 and drift_target:
                    try:
                        from prompt_prix.mcp.tools.drift import calculate_drift
                        drift_score = await calculate_drift(response, drift_target)
                    except ImportError:
                        pass  # Logged once by drift module
                    except Exception as e:
                        logger.warning(f"Drift calculation failed (fail open): {e}")

                if drift_score is not None and drift_score > self.drift_threshold:
                    result = RunResult(
                        test_id=test.id,
                        model_id=model_id,
                        status=RunStatus.SEMANTIC_FAILURE,
                        response=response,
                        latency_ms=latency_ms,
                        drift_score=drift_score,
                        failure_reason=f"Drift {drift_score:.3f} exceeds threshold {self.drift_threshold}",
                        react_trace=react_trace,
                    )
                else:
                    result = RunResult(
                        test_id=test.id,
                        model_id=model_id,
                        status=RunStatus.COMPLETED,
                        response=response,
                        latency_ms=latency_ms,
                        drift_score=drift_score,
                        react_trace=react_trace,
                    )

            self.state.add_result(result)
            return result

        except ReactLoopIncomplete as e:
            result = RunResult(
                test_id=test.id,
                model_id=model_id,
                status=RunStatus.SEMANTIC_FAILURE,
                response="",
                failure_reason=e.reason,
                react_trace=e.react_trace,
            )
            self.state.add_result(result)
            return result

        except Exception as e:
            result = RunResult(
                test_id=test.id,
                model_id=model_id,
                status=RunStatus.ERROR,
                error=str(e),
                latency_ms=None
            )
            self.state.add_result(result)
            return result
