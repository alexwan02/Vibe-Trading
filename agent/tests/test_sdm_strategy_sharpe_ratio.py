"""Strategy decay compares the rolling Sharpe against the strategy's own baseline."""

import json

import pytest

from src.strategy_store.decay import DecayEvaluator
from src.strategy_store.metrics import compute_decay_metrics, decay_inputs
from src.strategy_store.models import (
    Artifact,
    ArtifactStatus,
    ArtifactType,
    BenchResult,
    DecaySignal,
)
from src.strategy_store.sqlite_store import SqliteStrategyStore
from src.strategy_store.store import InMemoryStrategyStore
from src.tools.sdm_decay_scan_tool import SdmDecayScanTool
from src.tools.sdm_status_tool import SdmStatusTool

STEADY = [0.8] * 10
DROPPED = [3.0] * 5 + [1.1] * 5


def _history(chronological: list[float]) -> list[BenchResult]:
    return [BenchResult(sharpe=value) for value in reversed(chronological)]


def _signal(chronological: list[float]) -> DecaySignal:
    metrics = compute_decay_metrics(_history(chronological))
    return DecayEvaluator().evaluate_decay(**decay_inputs(metrics))


def test_sharpe_ratio_needs_disjoint_windows():
    assert compute_decay_metrics(_history(DROPPED))["sharpe_ratio"] == pytest.approx(
        1.1 / 3.0, abs=1e-4
    )
    assert compute_decay_metrics(_history(DROPPED[1:]))["sharpe_ratio"] is None


@pytest.mark.parametrize("baseline", [0.0, -0.5])
def test_sharpe_ratio_needs_a_positive_baseline(baseline):
    metrics = compute_decay_metrics(_history([baseline] * 5 + [-1.0] * 5))

    assert metrics["sharpe_ratio"] is None
    assert metrics["rolling_sharpe"] == -1.0


def test_decay_inputs_drop_absolute_sharpe_only_when_the_ratio_exists():
    with_ratio = decay_inputs(compute_decay_metrics(_history(STEADY)))
    without_ratio = decay_inputs(compute_decay_metrics(_history([0.8] * 3)))

    assert with_ratio["sharpe"] is None
    assert with_ratio["sharpe_ratio"] == 1.0
    assert without_ratio["sharpe"] == 0.8
    assert without_ratio["sharpe_ratio"] is None


@pytest.mark.parametrize(
    ("chronological", "expected"),
    [
        (STEADY, DecaySignal.HEALTHY),
        (DROPPED, DecaySignal.DECAYED),
        ([2.0] * 5 + [-0.2] * 5, DecaySignal.CRITICAL),
        ([0.8] * 3, DecaySignal.WARNING),
        ([-0.5] * 10, DecaySignal.CRITICAL),
    ],
    ids=["steady", "dropped", "turned-negative", "short-history", "negative-baseline"],
)
def test_strategy_signal(chronological, expected):
    assert _signal(chronological) == expected


def _store_with_strategy(backend, tmp_path, monkeypatch, chronological):
    store = (
        InMemoryStrategyStore()
        if backend == "memory"
        else SqliteStrategyStore(db_path=tmp_path / "sdm.db")
    )
    monkeypatch.setattr("src.tools.sdm_decay_scan_tool._get_store", lambda: store)
    monkeypatch.setattr("src.tools.sdm_status_tool._get_store", lambda: store)
    artifact_id = store.register_artifact(
        Artifact(
            id="",
            name="sharpe-ratio-strategy",
            type=ArtifactType.STRATEGY,
            universe="test",
            status=ArtifactStatus.ACTIVE,
        )
    )
    for day, sharpe in enumerate(chronological, start=1):
        store.record_bench(
            BenchResult(
                artifact_id=artifact_id,
                bench_type="periodic",
                sharpe=sharpe,
                created_at=f"2026-01-{day:02d}T00:00:00+00:00",
            )
        )
    return store, artifact_id


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_steady_strategy_below_one_stays_active(tmp_path, monkeypatch, backend):
    store, artifact_id = _store_with_strategy(backend, tmp_path, monkeypatch, STEADY)

    for _ in range(3):
        scan = json.loads(SdmDecayScanTool().execute())
        assert scan["summary"]["healthy"] == 1

    assert scan["transitions_applied"] == 0
    assert store.get_artifact(artifact_id).status == ArtifactStatus.ACTIVE


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_large_drop_above_one_is_reported_by_both_tools(tmp_path, monkeypatch, backend):
    _, artifact_id = _store_with_strategy(backend, tmp_path, monkeypatch, DROPPED)

    status = json.loads(
        SdmStatusTool().execute(action="decay_check", artifact_id=artifact_id)
    )
    scan = json.loads(SdmDecayScanTool().execute(dry_run=True))

    assert status["signal"] == "decayed"
    assert status["metrics"]["sharpe_ratio"] == pytest.approx(1.1 / 3.0, abs=1e-4)
    assert scan["artifacts"][0]["signal"] == "decayed"
