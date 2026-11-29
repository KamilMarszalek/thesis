"""Bounded offline W9.6B actual TCN / XSEC / W9.5B capital demonstration."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
import torch

from crypto_quant.execution.instruments import (
    InstrumentIdentity,
    InstrumentMapping,
    InstrumentMetadata,
    InstrumentRoute,
    MarketClass,
    Payoff,
    QuantityUnit,
)
from crypto_quant.portfolio.sleeves.persistence import HOUR, FoldSchedule
from crypto_quant.provenance.observations import MeasurementKind, ObservationKey
from crypto_quant.provenance.receipt_ledger import LedgerCheckpoint, observation_payload
from research.scripts.w9_5b_capital_demo import CapitalScenario, at, describe, hours
from research.serving.integrated_verification import report_summary, verify_tcn_pipeline
from research.serving.tcn_capital import (
    SP550_TRACKER,
    UNCAPPED_DIAGNOSTIC,
    TCNBinding,
    TCNCapitalRun,
    build_tcn,
    load_tcn,
    run_tcn_capital_pipeline,
    tcn_state_sha256,
)
from research.serving.tcn_features import (
    DAY,
    FIELDS,
    MACRO_FIELDS,
    WARMUP_HOURS,
    TCNFeatureSources,
)
from research.training.runtime import TrainingRuntime

D = Decimal
SOURCES = TCNFeatureSources(
    "w9-6b-invented-spot",
    "w9-6b-invented-daily",
    "w9-6b-invented-membership",
    "synthetic-roster",
    "w9-6b-invented-macro",
    "invented-btc-context",
    "invented-eth-context",
    10 * 10**9,
)
ADMISSION = "w9-6b-invented-perpetual-close"
FIRST_DECISION = 74
LAST_DECISION = 86
FUNDING_EDGES = (76, 80, 84, 88, 92)
VALUATIONS = tuple(range(72, 93, 2))
DECISIONS = tuple(range(FIRST_DECISION, LAST_DECISION + 1))
FOLD = FoldSchedule(0, at(0), at(hours(90)))


class TCNScenario(CapitalScenario):
    def __init__(self, directory: Path, n: int = 20) -> None:
        super().__init__(
            directory,
            filename="tcn.sqlite",
            ledger_id="w9-6b-synthetic-tcn",
            symbols=tuple(f"Q{i:03d}" for i in range(n)),
            initial="10000",
            initial_margin="0.8",
            gross="1.1",
            net="0.8",
            leverage="1.1",
        )
        self.symbols = tuple(self.instruments)
        self.spot: dict[str, InstrumentIdentity] = {}
        self.events: dict[str, str] = {}
        for symbol in self.symbols:
            perp = self.metadata[symbol]
            spot_id = InstrumentIdentity("invented-venue", MarketClass.SPOT, symbol, "spot-1")
            spot = InstrumentMetadata(
                spot_id,
                f"invented-spot-{symbol}",
                symbol,
                self.settlement,
                None,
                None,
                None,
                QuantityUnit.BASE_ASSET,
                Payoff.NONE,
                perp.listed_at,
                None,
                perp.valid_from,
                perp.valid_to,
                SOURCES.spot,
                None,
                "c" * 64,
            )
            link = InstrumentMapping(
                spot.scope_id,
                perp.scope_id,
                spot.record_id,
                perp.record_id,
                perp.valid_from,
                perp.valid_to,
                "d" * 64,
            )
            for record in (spot, link):
                self.records.append(record)
                self.entry("catalog", record.scope_id, hours(-2), hours(-1), (record.record_id,))
            self.spot[symbol] = spot_id
            instrument = self.instruments[symbol]
            self.instruments[symbol] = replace(
                instrument, route=InstrumentRoute(spot_id, self.identity[symbol])
            )

    def period(
        self,
        source: str,
        instrument: str,
        stamp: pd.Timestamp,
        period: pd.Timedelta,
        fields: dict[str, float],
        *,
        delay: int = 0,
    ) -> None:
        first = next(iter(fields.values()))
        key = ObservationKey(source, instrument, stamp)
        payload = observation_payload(
            key,
            "initial",
            0,
            first,
            MeasurementKind.COMPLETED_PERIOD,
            period_start=stamp,
            period_end=stamp + period,
            numeric_fields=fields,
        )
        self.deliver(payload, (stamp + period - at(0)).total_seconds() + delay)

    def activate(self, binding: TCNBinding, *, received: int = -3600) -> None:
        payload = observation_payload(
            binding.activation_key,
            "initial",
            0,
            binding.activation_value,
            MeasurementKind.POINT,
        )
        self.deliver(payload, received)

    def populate(self) -> None:
        start = -WARMUP_HOURS
        slots = np.arange(start, LAST_DECISION)
        day0 = at(hours(start)).floor("D")
        for stamp in pd.date_range(day0, FOLD.end_exclusive.floor("D"), freq="D"):
            second = int((stamp - at(0)).total_seconds())
            self.entry(SOURCES.membership, SOURCES.membership_scope, second, second, self.symbols)
        for j, symbol in enumerate(self.symbols):
            signal_id = self.spot[symbol].instrument_id
            rng = np.random.default_rng(947 + j)
            noise = rng.normal(0, 0.002, len(slots))
            returns = 0.003 * np.sin(slots / 15.0) + 0.0015 * np.sin(slots / (6.1 + j / 12.0) + j)
            returns += noise + (j - 10) * 0.0001
            price = (60 + j * 3) * np.exp(np.cumsum(returns))
            volume = 200000 + j * 1500 + rng.uniform(0, 10000, len(slots))
            trades = 50 + j + rng.uniform(0, 20, len(slots))
            for i, slot in enumerate(slots):
                c = float(price[i])
                o = float(price[i - 1]) if i else c
                values = (
                    o,
                    max(o, c) * 1.001,
                    min(o, c) * 0.999,
                    c,
                    float(volume[i]),
                    float(trades[i]),
                )
                self.period(
                    SOURCES.spot,
                    signal_id,
                    at(hours(int(slot))),
                    HOUR,
                    dict(zip(FIELDS, values, strict=True)),
                    delay=5,
                )
            for d, stamp in enumerate(
                pd.date_range(day0 - 30 * DAY, FOLD.end_exclusive.floor("D") - DAY, freq="D")
            ):
                self.period(
                    SOURCES.daily_spot,
                    signal_id,
                    stamp,
                    DAY,
                    {"quote_volume": float(6_000_000 + j * 101_000 + d * 1234)},
                )
            reference = D(str(100 + j))
            for slot in range(0, LAST_DECISION):
                self.period(
                    ADMISSION,
                    self.identity[symbol].instrument_id,
                    at(hours(slot)),
                    HOUR,
                    {"close": float(reference + D(slot) / 20)},
                )
            for h in range(72, 93):
                mark = reference + D(h - 72) / 5
                self.mark(symbol, hours(h), mark)
                if h in DECISIONS:
                    first = "0.15" if h == FIRST_DECISION else "500"
                    self.quote(
                        symbol,
                        hours(h, 2),
                        bid=mark - D("0.02"),
                        ask=mark + D("0.02"),
                        bid_size=first,
                        ask_size=first,
                    )
                if h in FUNDING_EDGES:
                    event = self.funding(symbol, hours(h), mark, D("0.0004"))
                    if h == FUNDING_EDGES[-1]:
                        self.events[symbol] = event
                    else:
                        k = FUNDING_EDGES.index(h)
                        left = VALUATIONS[0] if k == 0 else FUNDING_EDGES[k - 1]
                        self.witness(symbol, hours(left), hours(h), event)
        for j, scope in enumerate((SOURCES.macro_btc, SOURCES.macro_eth)):
            for s in range(start - 216, LAST_DECISION - 47):
                fields = {
                    MACRO_FIELDS[0][0]: float(
                        (10000 + j * 500) * np.exp(0.0001 * (s - start) + 0.03 * np.sin(s / 22))
                    ),
                    MACRO_FIELDS[0][1]: float(1 + 0.25 * np.sin(s / 20)),
                    MACRO_FIELDS[0][2]: float(1 + 0.2 * np.sin(s / 19 + 0.5)),
                    MACRO_FIELDS[0][3]: float(1 + 0.15 * np.sin(s / 9)),
                }
                self.period(
                    SOURCES.macro,
                    scope,
                    at(hours(s)),
                    HOUR,
                    {name: fields[name] for name in MACRO_FIELDS[j]},
                    delay=5,
                )

    def finish_funding(self) -> LedgerCheckpoint:
        for symbol, event in self.events.items():
            self.witness(symbol, hours(FUNDING_EDGES[-2]), hours(FUNDING_EDGES[-1]), event)
        return self.seal(hours(VALUATIONS[-1]))

    def append_future(self) -> LedgerCheckpoint:
        # At the terminal clock the later mark can change marked equity, never prior decisions.
        terminal = hours(VALUATIONS[-1])
        self.mark(self.symbols[0], terminal, "143", received=terminal + 1, revision=1)
        self.entry(
            SOURCES.membership, SOURCES.membership_scope, hours(96), hours(96), self.symbols[1:]
        )
        return self.seal(hours(96))


def write_model(path: Path, model_id: str, *, reverse: bool = False) -> TCNBinding:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(113)
        model = build_tcn()
    if reverse:
        with torch.no_grad():
            weight = model.head[-1].get_parameter("weight")
            weight.neg_()
            bias = model.head[-1].get_parameter("bias")
            bias.neg_()
    state = {
        name: tensor.detach().clone().contiguous() for name, tensor in model.state_dict().items()
    }
    with path.open("wb") as handle:
        torch.save({"artifact_class": "SYNTHETIC_ENGINEERING_FIXTURE", "state_dict": state}, handle)
    return TCNBinding(
        model_id,
        sha256(path.read_bytes()).hexdigest(),
        tcn_state_sha256(state),
        SOURCES.source_id,
        ObservationKey("w9-6b-invented-activation", model_id, at(hours(-2))),
        20 * 10**9,
    )


class Fixture:
    def __init__(self, root: Path, *, names: int = 20) -> None:
        torch.set_num_threads(1)
        runtime = TrainingRuntime(seed=0, device="cpu")
        self.model_path = root / "model.pt"
        self.intervention_path = root / "intervention.pt"
        self.binding = write_model(self.model_path, "invented-tcn")
        self.intervention_binding = write_model(
            self.intervention_path, "invented-tcn-reversal", reverse=True
        )
        self.model = load_tcn(self.binding, self.model_path, runtime)
        self.intervention_model = load_tcn(
            self.intervention_binding, self.intervention_path, runtime
        )
        self.scenario = TCNScenario(root, names)
        self.scenario.populate()
        self.scenario.activate(self.binding)
        self.scenario.activate(self.intervention_binding)
        ledger = self.scenario.ledger
        ledger.capture(sorted(self.scenario.deliveries, key=lambda row: row.ingested_at))
        self.scenario.deliveries.clear()
        incomplete_path = root / "tcn-incomplete.sqlite"
        copyfile(ledger.path, incomplete_path)
        self.incomplete_ledger = replace(ledger, path=incomplete_path)
        self.incomplete_checkpoint = self.incomplete_ledger.seal(at(hours(VALUATIONS[-1])))
        self.checkpoint = self.scenario.finish_funding()

    def context(
        self,
        *,
        checkpoint: LedgerCheckpoint | None = None,
        reverse: bool = False,
        turnover_policy: str = UNCAPPED_DIAGNOSTIC,
    ) -> dict[str, Any]:
        """Keyword evidence shared by the producer route and the independent verifier."""
        scenario = self.scenario
        return dict(
            model=self.intervention_model if reverse else self.model,
            sources=SOURCES,
            schedule=FOLD,
            ledger=self.incomplete_ledger
            if checkpoint == self.incomplete_checkpoint
            else scenario.ledger,
            checkpoint=checkpoint or self.checkpoint,
            roster=scenario.instruments,
            admission_source=ADMISSION,
            catalog_source_id="catalog",
            catalog_records=tuple(scenario.records),
            execution_policy=scenario.execution_policy,
            risk_policy=scenario.risk_policy,
            book_scope_id="w9-6b-synthetic-xsec",
            decision_clocks=tuple(at(hours(h)) for h in DECISIONS),
            valuation_times=tuple(at(hours(h)) for h in VALUATIONS),
            funding_edges=tuple(at(hours(h)) for h in FUNDING_EDGES),
            turnover_policy=turnover_policy,
        )

    def run(
        self,
        *,
        checkpoint: LedgerCheckpoint | None = None,
        reverse: bool = False,
        turnover_policy: str = UNCAPPED_DIAGNOSTIC,
    ) -> TCNCapitalRun:
        context = self.context(
            checkpoint=checkpoint, reverse=reverse, turnover_policy=turnover_policy
        )
        model, sources, schedule = (context.pop(k) for k in ("model", "sources", "schedule"))
        return run_tcn_capital_pipeline(model, sources, schedule, **context)

    def verify(
        self,
        result: TCNCapitalRun,
        *,
        checkpoint: LedgerCheckpoint | None = None,
        reverse: bool = False,
        turnover_policy: str = UNCAPPED_DIAGNOSTIC,
    ) -> dict[str, Any]:
        context = self.context(
            checkpoint=checkpoint, reverse=reverse, turnover_policy=turnover_policy
        )
        return report_summary(verify_tcn_pipeline(result, **context))


def digest(value: object) -> str:
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def report(fixture: Fixture, *, variants: bool) -> dict:
    baseline = fixture.run()
    replay = baseline.replay
    symbol_ids = {s: m.instrument_id for s, m in fixture.scenario.identity.items()}
    account = describe(replay, symbol_ids)
    first_nonzero = min(
        row.decision_at for row in baseline.target_book.capital_targets if row.weight
    )
    prices = replay.performance
    fills = replay.execution.fills
    proof: dict[str, Any] = {
        "predictions": len(baseline.predictions),
        "scores_sha256": digest(
            [(x.prediction_id, float(x.score).hex()) for x in baseline.predictions]
        ),
        "tensor_inputs_sha256": digest([x.tensor_id for x in baseline.inputs]),
        "roster_size": len(fixture.scenario.symbols),
        "signs": sorted(
            {int(np.sign(float(x.weight))) for x in baseline.target_book.capital_targets}
        ),
        "funding_owned_signs": sorted(
            {int(np.sign(float(x["owned_quantity"]))) for x in account["funding_settlements"]}
        ),
        "fills": len(fills),
        "orders": len(replay.execution.orders),
        "first_nonzero": first_nonzero.isoformat(),
        "later_sizing_uses_changed_equity": any(
            row.account.equity != replay.sizing[0].account.equity
            for row in replay.sizing
            if row.account.equity is not None
        ),
        "performance": account["performance"],
        "order_status_counts": {
            status: sum(row.status.value == status for row in replay.execution.orders)
            for status in sorted({row.status.value for row in replay.execution.orders})
        },
        "terminal_exposure": {
            "gross": str(replay.reconciled[-1].gross),
            "net": str(replay.reconciled[-1].net),
            "long_positions": sum(q > 0 for _, q in replay.reconciled[-1].open_quantities),
            "short_positions": sum(q < 0 for _, q in replay.reconciled[-1].open_quantities),
        },
    }
    assert proof["signs"] == [-1, 0, 1] and set(proof["funding_owned_signs"]) >= {-1, 1}
    assert len(fills) > 0 and prices.final_equity is not None
    assert proof["order_status_counts"].get("PARTIAL", 0) > 0
    assert proof["terminal_exposure"]["net"] != "0"
    proof["verification"] = fixture.verify(baseline)
    tracked = fixture.run(turnover_policy=SP550_TRACKER)
    tracked_weights = [float(x.weight) for x in tracked.target_book.capital_targets]
    proof["sp550_tracker"] = {
        "turnover_policy": SP550_TRACKER,
        "fills": len(tracked.replay.execution.fills),
        "orders": len(tracked.replay.execution.orders),
        "long_targets": sum(w > 0 for w in tracked_weights),
        "short_targets": sum(w < 0 for w in tracked_weights),
        "max_target_gross": max(
            sum(
                abs(float(x.weight))
                for x in tracked.target_book.capital_targets
                if x.decision_at == t
            )
            for t in {x.decision_at for x in tracked.target_book.capital_targets}
        ),
        "performance": describe(tracked.replay, symbol_ids)["performance"],
        "verification": fixture.verify(tracked, turnover_policy=SP550_TRACKER),
    }
    assert proof["verification"]["disposition"] == "PASS"
    assert proof["sp550_tracker"]["verification"]["disposition"] == "PASS"
    if variants:
        reversed_run = fixture.run(reverse=True)
        incomplete = fixture.run(checkpoint=fixture.incomplete_checkpoint)
        future = fixture.run(checkpoint=fixture.scenario.append_future())
        base_scores = tuple(x.score for x in baseline.predictions)
        reversed_scores = tuple(x.score for x in reversed_run.predictions)
        assert reversed_scores == tuple(-x for x in base_scores)
        base_targets = tuple(x.weight for x in baseline.target_book.capital_targets)
        reversed_targets = tuple(x.weight for x in reversed_run.target_book.capital_targets)
        changed_targets = sum(x != y for x, y in zip(base_targets, reversed_targets, strict=True))
        assert changed_targets > 0 and reversed_run.replay.execution.fills != fills
        proof.update(
            intervention_changed_targets=changed_targets,
            intervention_changed_ranks=not baseline.target_book.support.ranks.equals(
                reversed_run.target_book.support.ranks
            ),
            intervention_changed_fills=True,
            inputs_invariant=[x.tensor_id for x in baseline.inputs]
            == [x.tensor_id for x in future.inputs],
            predictions_invariant=baseline.predictions == future.predictions,
            ranks_invariant=baseline.target_book.support.ranks.equals(
                future.target_book.support.ranks
            ),
            targets_invariant=baseline.target_book.capital_targets
            == future.target_book.capital_targets,
            earlier_orders_and_fills_invariant=replay.execution.orders
            == future.replay.execution.orders
            and fills == future.replay.execution.fills,
            earlier_sizing_invariant=replay.sizing == future.replay.sizing,
            missing_funding_withholds_equity=incomplete.replay.performance.final_equity is None,
            incomplete_verification=fixture.verify(
                incomplete, checkpoint=fixture.incomplete_checkpoint
            ),
            intervention_verification=fixture.verify(reversed_run, reverse=True),
        )
        assert proof["incomplete_verification"]["disposition"] == "PASS"
        assert proof["intervention_verification"]["disposition"] == "PASS"
        assert all(
            proof[k]
            for k in (
                "intervention_changed_ranks",
                "inputs_invariant",
                "predictions_invariant",
                "ranks_invariant",
                "targets_invariant",
                "earlier_orders_and_fills_invariant",
                "earlier_sizing_invariant",
                "missing_funding_withholds_equity",
            )
        )
    proof["logical_digest"] = digest(proof)
    return proof


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", type=int, default=20, choices=(20, 50, 100))
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="w9-6b-tcn-") as temporary:
        print(
            json.dumps(
                report(Fixture(Path(temporary), names=args.names), variants=not args.baseline_only),
                sort_keys=True,
                indent=2,
                default=str,
            )
        )


if __name__ == "__main__":
    main()
