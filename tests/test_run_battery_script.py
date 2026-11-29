"""Regression coverage for the headless battery runner entry point."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest


@pytest.mark.asyncio
async def test_headless_script_runs_battery_with_real_runner(tmp_path, monkeypatch, capsys):
    """Exercise CLI setup and BatteryRunner without contacting an inference server."""
    from prompt_prix.mcp.registry import clear_adapter
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_battery.py"
    script = runpy.run_path(str(script_path))
    script_globals = script["main"].__globals__
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text('{"prompts": [{"id": "smoke", "user": "Say hello"}]}', encoding="utf-8")
    server_url = "http://localhost:1234"
    adapter = SimpleNamespace(
        get_available_models=AsyncMock(),
        get_models_by_server=lambda: {server_url: ["offline-model"]},
    )
    monkeypatch.setitem(script_globals, "load_servers_from_env", lambda: [{"url": server_url}])
    monkeypatch.setitem(script_globals, "PooledLocalInferenceAdapter", lambda **kwargs: adapter)
    monkeypatch.setattr(sys, "argv", [str(script_path), str(benchmark), "--random", "1"])

    async def fake_complete_stream(**kwargs):
        yield "Hello from the mocked inference boundary"

    clear_adapter()
    try:
        with (
            patch("prompt_prix.react.dispatch.complete_stream", fake_complete_stream),
            patch("prompt_prix.battery.complete", AsyncMock(return_value="warmup")),
        ):
            await script["main"]()
    finally:
        clear_adapter()

    output = capsys.readouterr().out
    assert "Completed: 1" in output
    assert "offline-model" in output
