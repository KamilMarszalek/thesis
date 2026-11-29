"""The W9.6B performance indexes preserve the accepted W9.5 engine results exactly."""

import pytest

from crypto_quant.accounting.funding import actual_funding
from crypto_quant.execution.fill_replay import ActualPositionHistory
from crypto_quant.execution.instruments import InstrumentCatalog
from research.scripts import w9_6b_tcn_demo as demo
from research.serving.tcn_capital import SP550_TRACKER


def _original_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route every optimized call through the inherited unindexed, uncached code paths."""

    def scan(self, cutoff):
        self.snapshot.require_coverage(cutoff)
        return self._scan_visible(cutoff)

    monkeypatch.setattr(ActualPositionHistory, "_chronological", lambda self: None)
    monkeypatch.setattr(InstrumentCatalog, "_visible", scan)
    original = actual_funding._event_lineage
    calls = []

    def uncached(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(actual_funding, "_event_lineage", uncached)


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    return demo.Fixture(tmp_path_factory.mktemp("w96b-equivalence"))


@pytest.mark.parametrize("policy", ["UNCAPPED_C12_DESIRED_DIAGNOSTIC_V1", SP550_TRACKER])
def test_indexed_engine_matches_inherited_paths_on_actual_tcn_route(fixture, monkeypatch, policy):
    optimized = fixture.run(turnover_policy=policy)
    with monkeypatch.context() as patch:
        _original_paths(patch)
        reference = fixture.run(turnover_policy=policy)
    assert optimized.target_book.capital_targets == reference.target_book.capital_targets
    assert optimized.replay == reference.replay
    assert optimized.replay.execution.history.changes


def test_indexed_engine_matches_inherited_paths_on_scenario_route(tmp_path, monkeypatch):
    from research.scripts.w9_6b_scenario_fixture import write_fixture
    from tests.canonical.test_w9_6b_scenario import _scenario_replay

    config = write_fixture(tmp_path / "fixture")
    optimized, _ = _scenario_replay(config, conditional=True)
    with monkeypatch.context() as patch:
        _original_paths(patch)
        reference, _ = _scenario_replay(config, conditional=True, tag="reference")
    assert optimized == reference and optimized.reconciled_funding.cashflows


def test_history_index_declines_non_chronological_books(fixture):
    replay = fixture.run().replay
    history = replay.execution.history
    changes = history.changes
    assert len(changes) > 2 and history._chronological() is not None
    shuffled = ActualPositionHistory(
        history.book_id, history.start_at, history.through, history.instruments, changes[::-1]
    )
    if changes[0].fill.executed_at != changes[-1].fill.executed_at:
        assert shuffled._chronological() is None
