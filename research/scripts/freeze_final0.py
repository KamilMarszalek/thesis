"""FINAL-0 contract: one candidate, one deployment fit, one confirmatory test, frozen blind.

Everything in this file is written before any 2026 bar is touched, and most of it is written
so that it cannot quietly be rewritten afterwards: the endpoint, the inference procedure, the
success rule and the interpretation map are fixed here, in advance, precisely because they
are the things a researcher is most tempted to adjust once the answer is visible.

The candidate was chosen after three years of development work on 2019-2025. That is stated
plainly rather than dressed up. What the holdout can offer is not a clean estimate of the
whole research programme -- it is one unseen evaluation of one frozen strategy.
"""

# ruff: noqa: E501
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from research.xsec import deployment, magnitude, persistence, sizing, slow, tracking
from research.xsec.blend import RATIO
from research.xsec.economics import LEG_GROSS as SLEEVE_LEG_GROSS
from research.xsec.economics import QUANTILE

OUT = Path("artifacts/final0")
FREEZE = OUT / "contract_freeze.json"
HASHES = OUT / "source_hashes.json"

SOURCES = {
    # The universe and the features the candidate stands on.
    "xsec1_universe_freeze": "artifacts/xsec1/universe_freeze.json",
    "xsec1_universe_symbols": "artifacts/xsec1/universe_symbols.txt",
    "xsec1_universe_members": "artifacts/xsec1/universe_members.parquet",
    "xsec1_panel_manifest": "artifacts/xsec1/panel_manifest.json",
    "universe_module": "research/xsec/universe.py",
    "features_module": "research/xsec/features.py",
    "panel_module": "research/xsec/panel.py",
    "klines_module": "research/xsec/klines.py",
    "vision_module": "research/xsec/vision.py",
    "futures_module": "research/xsec/futures.py",
    "execution_module": "research/xsec/execution.py",
    # The horizon, the target and the model specification.
    "slow_module": "research/xsec/slow.py",
    "magnitude_module": "research/xsec/magnitude.py",
    "persistence_module": "research/xsec/persistence.py",
    "sizing_module": "research/xsec/sizing.py",
    "blend_module": "research/xsec/blend.py",
    "economics_module": "research/xsec/economics.py",
    "tracking_module": "research/xsec/tracking.py",
    "metrics_module": "research/xsec/metrics.py",
    "deployment_module": "research/xsec/deployment.py",
    "xsec4_contract_freeze": "artifacts/xsec4/contract_freeze.json",
    "xsec4_target_manifest": "artifacts/xsec4/target_manifest.json",
    "xsec4_censoring_freeze": "artifacts/xsec4/censoring_freeze.json",
    "xsec6_contract_freeze": "artifacts/xsec6/contract_freeze.json",
    "xsec6_decision_freeze": "artifacts/xsec6/decision_freeze.json",
    "xsec7_contract_freeze": "artifacts/xsec7/contract_freeze.json",
    "xsec7_decision_freeze": "artifacts/xsec7/decision_freeze.json",
    # The candidate itself, and the audits that bear on how it must be run.
    "port1_contract_freeze": "artifacts/port1/contract_freeze.json",
    "port1_decision_freeze": "artifacts/port1/decision_freeze.json",
    "port1_verification": "artifacts/port1/verification.json",
    "port1_economics_hourly": "artifacts/port1/economics/hourly.parquet",
    "port1_book_d_hourly": "artifacts/port1/economics/blend/hourly.parquet",
    "stat1_contract_freeze": "artifacts/stat1/contract_freeze.json",
    "stat1_decision_freeze": "artifacts/stat1/decision_freeze.json",
    "xsec8a_decision_freeze": "artifacts/xsec8a/decision_freeze.json",
    "xsec8b_decision_freeze": "artifacts/xsec8b/decision_freeze.json",
    # The code paths the deployment fit reuses unchanged.
    "run_xsec2": "research/scripts/run_xsec2.py",
    "run_xsec3": "research/scripts/run_xsec3.py",
    "run_xsec4": "research/scripts/run_xsec4.py",
    "run_xsec6": "research/scripts/run_xsec6.py",
    "run_xsec7": "research/scripts/run_xsec7.py",
    "build_xsec4_targets": "research/scripts/build_xsec4_targets.py",
}

HOLDOUT_HOURS = 5832
POWER_GRID = [0.0, 0.5, 0.75, 0.889465, 1.0, 1.25, 1.5]
OUTER_SIMULATIONS = 1000
INNER_RESAMPLES = 1000
OUTER_SEED = 20260922
COVERAGE_FLOOR = 0.98
POWER_TARGET = 0.80
COST_GRID = [0.0, 0.0005, 0.0010, 0.0015, 0.0025, 0.0050]
SUBPERIODS = [
    ["2026-01-01", "2026-02-28"],
    ["2026-03-01", "2026-04-30"],
    ["2026-05-01", "2026-06-30"],
    ["2026-07-01", "2026-08-31"],
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if FREEZE.exists():
        raise RuntimeError("The FINAL-0 contract is already frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = dict(created_at=datetime.now(UTC).isoformat(), phase="FINAL-0",
                  artifacts={name: digest(path) for name, path in SOURCES.items()})
    HASHES.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    source_digest = hashlib.sha256(
        json.dumps(hashes["artifacts"], sort_keys=True).encode("utf-8")
    ).hexdigest()
    cutoff = deployment.training_cutoff()
    cutoff_value = cutoff.pop("last_signal_timestamp_value")
    ranked, features, feature_hash, normalisation = deployment.ranked_features()

    contract = dict(
        phase="FINAL-0",
        title="Pre-holdout candidate and confirmatory protocol freeze",
        created_at=datetime.now(UTC).isoformat(),
        question=(
            "Can one final candidate, one deployment training procedure, one causal live "
            "scoring procedure, one primary confirmatory test and one interpretation map be "
            "fixed entirely before 2026 is seen, so that the untouched holdout can later be "
            "evaluated once?"
        ),
        kind="PROTOCOL DESIGN AND CANDIDATE FREEZE ONLY",
        is_not="the final holdout evaluation",
        holdout_ban=dict(
            span=[str(deployment.HOLDOUT_START), str(deployment.HOLDOUT_END)],
            forbidden=["download", "inspect archives", "inspect prices", "inspect listings",
                       "inspect funding", "inspect futures", "inspect returns",
                       "inspect coverage", "generate predictions", "construct portfolios",
                       "compute any P&L"],
            nominal_hourly_grid=HOLDOUT_HOURS,
            nominal_grid_status=(
                "a predeclared intended sample size, taken from the calendar; it is not "
                "verified against any 2026 data in this phase"
            ),
        ),
        methodological_status=dict(
            candidate_selection="POST-HOC DEVELOPMENT SELECTION",
            statement=(
                "The final candidate is selected after extensive exploration of the "
                "2019-2025 development corpus, so candidate selection itself is post-hoc. "
                "The 2026 holdout remains untouched and can provide a genuinely unseen "
                "evaluation of the one candidate frozen here."
            ),
            permitted_wording=(
                "one final candidate selected on development data, evaluated once on a "
                "previously untouched holdout"
            ),
            forbidden_language=["alpha proven", "independent proof", "guaranteed live edge",
                                "unbiased estimate of all research attempts"],
            does_not_make_port1_pass=(
                "FINAL-0 is a separate programme-level protocol phase, created after STAT-1 "
                "showed the historical absolute gate to be strongly underpowered. This does "
                "not make PORT-1 pass its earlier contract. It freezes a single candidate "
                "for one untouched final evaluation."
            ),
            earlier_eligibility_fields_untouched=(
                "Fields reading ELIGIBLE FOR FINAL PRE-HOLDOUT AUDIT: NO were verdicts under "
                "earlier phase contracts and are not overwritten or reinterpreted."
            ),
        ),
        final_candidate=dict(
            name="PORT-1 FIXED 50/50 BLEND",
            desired_portfolio="w_FINAL(t) = 0.5 * w_X7(t) + 0.5 * w_B3(t)",
            ratio=[RATIO, 1.0 - RATIO],
            renormalise_gross=False,
            turnover_cap_annual=tracking.PRIMARY_ANNUAL_TURNOVER,
            turnover_cap_applied="once, after blending",
            components=dict(
                A="XSEC-7 magnitude-aware cross-sectional Ridge strategy",
                B="B3_WEEKLY frozen anchor, slow.ANCHORS['B3_WEEKLY']",
            ),
            forbidden=["alternative ratio", "beta overlay", "dynamic allocation",
                       "risk parity", "regime switching", "confidence timing", "PORT-2",
                       "any alternative final candidate"],
        ),
        selection_rationale=dict(
            status="SELECTION RATIONALE, NOT A STATISTICAL VERDICT",
            reasons=[
                "it is already completely frozen",
                "the blend ratio was never tuned",
                "both components have distinct signal definitions",
                "it produced the strongest development risk profile",
                "it materially reduced volatility and drawdown",
                "it preserves the cross-sectional, approximately market-neutral architecture",
                "it requires no new predictive hypothesis",
            ],
            recorded_against_it=(
                "PORT-1 did not pass its frozen P4/P5 decision rule. Selection for final "
                "holdout evaluation does not change that."
            ),
        ),
        beta_overlay=dict(
            in_scope=False,
            forbidden_components=["BTC long sleeve", "ETH sleeve", "market factor",
                                  "long bias", "70/30 long-short", "variable beta"],
            status="FUTURE APPLICATION IDEA ONLY",
            note=(
                "If studied after HOLDOUT-1, 2026 can no longer be treated as pristine for "
                "selecting or tuning a beta overlay."
            ),
        ),
        deployment_model=dict(
            specification="the frozen XSEC-6 specification, unchanged",
            estimator="sklearn.linear_model.Ridge",
            alpha=slow.RIDGE_ALPHA,
            features=features,
            ranked_features=ranked,
            feature_count=len(features),
            feature_list_sha256=feature_hash,
            normalisation=normalisation,
            target=f"{magnitude.RAW_TARGET}: raw {slow.HORIZON_HOURS} hour log return minus its own timestamp's cross-sectional median, in float64",
            training_target=f"{magnitude.TRAIN_TARGET}: the raw target winsorised at the {magnitude.LOWER_PERCENTILE} and {magnitude.UPPER_PERCENTILE} percentiles of the training partition only",
            horizon_hours=slow.HORIZON_HOURS,
            sample_weight="1 / N_t, so every timestamp carries the same total weight",
            fits_allowed=1,
            forbidden=["hyperparameter selection", "HGB", "LSTM", "refit alternatives",
                       "model selection of any kind"],
        ),
        eligibility=dict(
            train_row="features available and a valid training label",
            live_score_row="features available only",
            implementation=dict(train="research.xsec.deployment.train_eligible",
                                score="research.xsec.deployment.score_eligible"),
            a_prediction_may_never_depend_on=[deployment.SIGNAL_TARGET, deployment.EXECUTION_TARGET,
                                              "future delisting", "future price",
                                              "future executability"],
            old_function_reused=False,
            lesson_from="XSEC-8A: score availability is not label availability",
            cross_section_denominator=(
                "counted over score-eligible rows themselves, never from a label-derived count"
            ),
            minimum_cross_section=slow.MIN_CROSS_SECTION,
        ),
        training_cutoff=cutoff,
        training_data=dict(
            allowed="all eligible development observations up to the frozen cutoff",
            forbidden=["evaluating its economics on 2019-2025",
                       "a new development backtest",
                       "comparing final-fit coefficients by P&L",
                       "using development performance to decide whether to keep the fit"],
            status="the final fit is a deployment artifact, not another experiment",
        ),
        structural_verification=dict(
            allowed=["feature count", "feature names", "feature order", "no NaN coefficients",
                     "finite intercept", "exact alpha", "training rows above zero",
                     "finite sample weights", "train-only winsor bounds saved",
                     "no timestamp at or beyond the cutoff", "no target crossing 2026",
                     "deterministic refit reproduces the coefficients",
                     "coefficient sha256 saved"],
            forbidden=["final-fit IC", "final-fit Sharpe", "final-fit P&L",
                       "final-fit return", "comparison of multiple fits"],
        ),
        universe=dict(
            rule="the frozen XSEC-1 point-in-time rule, unchanged",
            parameters=json.loads(Path("artifacts/xsec1/universe_freeze.json").read_text())["rule"],
            precomputed_2026_constituents=False,
            evolution="the universe must evolve causally at evaluation time",
            new_listings="an asset may enter only when every existing eligibility condition is satisfied",
            delistings="the existing frozen forced-exit machinery applies",
            forbidden=["using present-day symbol availability",
                       "backfilling future listing information",
                       "retaining an asset because we later know it survived"],
        ),
        raw_data_gaps=dict(
            principle="XSEC-8B: exchange-wide no-trade intervals are genuine gaps",
            forbidden=["synthetic bars", "forward fill", "interpolation",
                       "invented zero-volume candles", "bridging a gap to preserve coverage"],
            consequence=(
                "if raw information a feature needs is missing, that signal timestamp is "
                "unavailable under the frozen feature semantics"
            ),
        ),
        pipeline=[
            "raw point-in-time data", "point-in-time universe", "frozen features",
            "score_eligible, features only", "final frozen Ridge prediction",
            "frozen magnitude transformation",
            f"frozen {persistence.WINDOW_HOURS} hour persistence",
            "XSEC-7 magnitude sizing", "B3_WEEKLY desired book",
            "fixed 50/50 blend", "one shared 24x turnover cap", "execution lag",
            "funding", "transaction costs", "forced exit machinery", "P&L",
        ],
        pipeline_note="no other decision stage exists",
        warm_up=dict(
            allowed=(
                "historical information strictly before 2026 may initialise 2026 signals: "
                "rolling features, return_168h, persistence history and any causal trailing state"
            ),
            not_contamination="past information is available live",
            forbidden="using any 2026 observation to backfill initial state",
            required_lookback_hours=dict(
                longest_feature_window=720,
                persistence_window=persistence.WINDOW_HOURS,
                universe_trailing_days=30,
                universe_minimum_history_days=90,
                market_beta_window_hours=720,
                total_recommended_hours=720 + persistence.WINDOW_HOURS,
                earliest_bar_needed=str(deployment.HOLDOUT_START - pd.Timedelta(hours=720 + persistence.WINDOW_HOURS)),
                universe_history_needed_days=90 + 30,
            ),
        ),
        execution=dict(
            venue="Binance USD-M perpetuals",
            execution_lag_hours=tracking.ENTRY_OFFSET_HOURS,
            cost_one_way=tracking.COST_ONE_WAY,
            cost_basis="actual traded notional",
            funding="exact frozen implementation",
            turnover_budget_annual=tracking.PRIMARY_ANNUAL_TURNOVER,
            turnover_budget_kind="discretionary; forced exits do not consume it",
            forced_exits="unchanged",
            cash="unchanged",
            desired_leverage_limit=1.0,
            quantile=QUANTILE,
            leg_gross=SLEEVE_LEG_GROSS,
            sleeves=tracking.SLEEVES,
            sizing_leg_gross=sizing.LEG_GROSS,
            parameter_changes_after_holdout_opens="forbidden",
        ),
        primary_holdout_question=(
            "Does the frozen final candidate generate positive after-cost net returns on the "
            "untouched 2026 holdout?"
        ),
        primary_endpoint=dict(
            statistic="mean hourly net return over the full evaluable holdout",
            inference="one pooled 336 hour block bootstrap over the entire holdout return path",
            block_hours=slow.BOOTSTRAP_BLOCK_HOURS,
            resamples=INNER_RESAMPLES,
            seed=0,
            lower_quantile=0.025,
            upper_quantile=0.975,
            implementation="research.xsec.metrics.block_bootstrap_ic",
            statistical_success="bootstrap lower bound for the mean net return > 0",
        ),
        why_pooled=dict(
            reason=(
                "The final holdout is one genuinely unseen sample. The confirmatory object is "
                "the performance of one frozen strategy over one untouched period, so the test "
                "is one pooled interval rather than a conjunction across windows."
            ),
            not_repeating="the historical P4 rule of four separately significant windows out of six",
            stat1_finding="that conjunction was shown to have extremely low power",
            does_not_modify_history=(
                "this choice does not modify or reinterpret historical P4, which stands as it was"
            ),
        ),
        primary_success_rule=dict(
            H1="net total > 0",
            H2="pooled 336h bootstrap lower bound > 0",
            requires="both",
            economic_sign_checks=["total holdout net return > 0", "annualised net mean > 0"],
            additional_gates_after_seeing_the_holdout="forbidden",
        ),
        interpretation_map=dict(
            CASE_A=dict(condition="net > 0 and bootstrap lower > 0",
                        verdict="POSITIVE CONFIRMATORY EVIDENCE",
                        permitted_wording=(
                            "The frozen candidate generated statistically positive after-cost "
                            "mean returns on the untouched holdout under the pre-specified "
                            "inference procedure."
                        ),
                        still_forbidden="alpha proven"),
            CASE_B=dict(condition="net > 0 and bootstrap lower <= 0",
                        verdict="ECONOMICALLY POSITIVE, STATISTICALLY INCONCLUSIVE"),
            CASE_C=dict(condition="net <= 0",
                        verdict="ECONOMIC VALIDATION FAILED",
                        note="this holds even if the interval overlaps zero"),
            CASE_D=dict(condition="a technical or data integrity failure prevents fair evaluation",
                        verdict="NOT EVALUABLE", note="no rescue"),
        ),
        secondary_metrics=dict(
            status="descriptive only; none may override the primary verdict",
            fields=["annualised net return", "total net return", "price-only contribution",
                    "funding contribution", "transaction-cost contribution",
                    "annualised volatility", "Sharpe", "Sortino", "max drawdown",
                    "realised turnover", "desired turnover", "break-even one-way cost",
                    "mean desired gross", "mean realised gross", "net exposure", "cash",
                    "concentration", "BTC beta", "market beta", "tracking error"],
        ),
        secondary_subperiods=dict(
            periods=SUBPERIODS,
            reported=["net return", "Sharpe", "drawdown", "turnover"],
            status="descriptive only; not gates",
            forbidden=["requiring k of 4 positive periods",
                       "bootstrapping a subperiod for a decision"],
        ),
        component_attribution=dict(
            books=["XSEC-7 component", "B3 component", "final 50/50 blend"],
            status="descriptive only",
            primary_verdict_applies_to="the frozen blend alone",
            forbidden="choosing a different winner after seeing them",
        ),
        benchmarks=dict(names=["BTC buy-and-hold", "ETH buy-and-hold",
                               "equal-weight available crypto market proxy, if already defined causally"],
                        status="context only; they do not determine pass or fail",
                        sp500_required=False),
        market_neutrality_diagnostic=dict(
            regressions=["holdout candidate return against BTC return",
                         "holdout candidate return against the frozen crypto market factor"],
            reported=["beta", "correlation", "intercept where methodologically appropriate"],
            beta_zero_required=False,
            retroactive_hedging="forbidden",
        ),
        cost_sensitivity=dict(grid=COST_GRID, primary_always=tracking.COST_ONE_WAY,
                              status="sensitivity only",
                              forbidden="selecting another cost after the result"),
        holdout_coverage_gate=dict(
            minimum_strategy_state_coverage=COVERAGE_FLOOR,
            applies="before any P&L in the future HOLDOUT-1 phase",
            denominator=(
                "timestamps at which the market and data framework would otherwise permit a "
                "causal portfolio decision"
            ),
            denominator_is_not="hours later known to have an evaluable favourable outcome",
            lesson_preserved="XSEC-8A: score availability is not label availability",
            permitted_causes_of_loss=["raw availability", "feature availability",
                                      "causal universe eligibility", "persistence history",
                                      "execution availability"],
            label_may_control_whether_a_score_exists=False,
            on_failure="STOP BEFORE ECONOMIC VERDICT; FINAL HOLDOUT: NOT EVALUABLE UNDER FROZEN PROTOCOL",
            threshold_may_be_lowered=False,
        ),
        holdout_power_audit=dict(
            noise_source="frozen PORT-1 development returns only",
            nominal_sample_hours=HOLDOUT_HOURS,
            block_hours=slow.BOOTSTRAP_BLOCK_HOURS,
            outer_simulations=OUTER_SIMULATIONS,
            inner_resamples=INNER_RESAMPLES,
            outer_seed=OUTER_SEED,
            true_sharpe_grid=POWER_GRID,
            anchor={"0.889465": "the observed development PORT-1 pooled Sharpe, a descriptive anchor only"},
            uses_2026=False,
            power_target=POWER_TARGET,
            power_does_not_change_the_test=True,
            if_underpowered=dict(
                record="HOLDOUT TEST UNDERPOWERED FOR SHARPE 1.0",
                forbidden=["shortening the block", "lowering confidence", "changing the endpoint",
                           "increasing the holdout by peeking", "adding 2025", "adding beta"],
            ),
        ),
        go_no_go=dict(
            meaning="whether the protocol is scientifically interpretable, not whether it will pass",
            conditions={
                "G1": "final candidate fully frozen",
                "G2": "final model training contract fully frozen",
                "G3": "final fit structurally verified",
                "G4": "no development P&L from the final deployment fit",
                "G5": "causal scoring separated from label availability",
                "G6": "final universe rules frozen",
                "G7": "costs, execution and funding frozen",
                "G8": "primary endpoint frozen",
                "G9": "interpretation map frozen",
                "G10": "holdout power quantified",
                "G11": "all source hashes recorded",
                "G12": "no 2026 data accessed",
            },
            eighty_percent_power_required_for_go=False,
            low_power_note="a low-power holdout may still be useful, but the interpretation must acknowledge it",
        ),
        no_rescue_after_holdout=dict(
            rule="once HOLDOUT-1 opens 2026, the primary programme ends",
            forbidden=["retraining", "beta addition", "blend change",
                       "cost assumption change", "feature change", "target change",
                       "universe change", "confidence overlay", "exclusion of bad months",
                       "exclusion of bad symbols", "changing the bootstrap",
                       "changing the success criteria"],
            afterwards="further research must use a new future dataset; 2026 cannot be reclaimed as pristine",
        ),
        models_fitted_in_this_phase=1,
        models_fitted_note="exactly one deployment Ridge, never evaluated economically",
        holdout_accessed=False,
        committed=False,
        source_hashes_sha256=source_digest,
    )
    payload = json.dumps(contract, sort_keys=True).encode("utf-8")
    contract["contract_sha256"] = hashlib.sha256(payload).hexdigest()
    FREEZE.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    print(f"contract_sha256 = {contract['contract_sha256']}")
    print(f"source_hashes_sha256 = {source_digest}")
    print(f"{len(SOURCES)} sources pinned")
    print(f"training cutoff = {cutoff_value}")
    print(f"feature list sha256 = {feature_hash}")


if __name__ == "__main__":
    main()
