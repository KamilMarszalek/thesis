"""Write EXPERIMENT_PROTOCOL.json, MODEL_CONFIGURATIONS.json and PROTOCOL_FREEZE.json (once)."""

import platform

from research.thesis_experimental_study import common as C
from research.thesis_experimental_study import plan as P
from research.thesis_experimental_study import select as S

FROZEN_CODE = ["common.py", "data.py", "models.py", "losses.py", "train.py", "ridge.py", "evaluate.py",
               "select.py", "labels.py", "plan.py", "build_inputs.py"]


def protocol_json():
    return dict(
        study="THESIS-EXPERIMENTAL-STUDY",
        protocol_markdown="EXPERIMENT_PROTOCOL.md",
        folds=dict(tuning=list(C.TUNE_FOLDS), confirmation=list(C.CONFIRM_FOLDS), final_window=C.FINAL_WINDOW,
                   purge_hours=C.PURGE_HOURS, historical_epochs=list(C.HIST_EPOCHS)),
        seeds=dict(model_seed="1729 + window + 1000 * k", batch_plan_seed=C.BATCH_SEED,
                   phase2=[0, 1, 2, 3, 4], screening=[0, 1, 2], best_of_budget_extra=[3, 4], phase4_5=[0, 1, 2],
                   confirmation=[0, 1, 2, 3, 4], final=[0, 1, 2, 3, 4]),
        constants=dict(DELTA=S.DELTA, NI_MARGIN=S.NI_MARGIN, SHARPE_GUARD=S.SHARPE_GUARD, ALPHA=S.ALPHA,
                       MAX_FINALISTS=S.MAX_FINALISTS, E_MAX=P.CURVE["max"], min_assets_ic=20,
                       ic_bootstrap=dict(block_hours=336, resamples_confirmatory=2000, seed=0),
                       sharpe_bootstrap="replication economic_helpers.fold_bootstrap (20-day blocks within folds)"),
        defaults=P.DEFAULTS,
        representations={"F0": 22, "F1": 21, "F2": 29, "F3": 13, "F4": 19, "F5": 15},
        losses={"L0": "MSE (standardised target)", "L1": "standard RankNet", "L2": "RankNet |dy| (alpha_tail 0)",
                "L3": "weighted RankNet (alpha_tail 2, system)"},
        screening={f: [dict(capacity=c, lr=lr) for c, lr in P.SCREEN[f]] for f in P.FAMILY},
        sweep_dimensions_priority={"TCN": "hidden, blocks, kernel, dilations, dropout",
                                   "LSTM/GRU": "hidden, layers, dropout, head",
                                   "TRANSFORMER": "d_model, layers, heads, ffn, dropout, positional encoding, head",
                                   "MLP": "layers, width, dropout, head"},
        sweep_max_variants=14, sweep_max_combinations=2, interaction_combinations_per_finalist=1,
        sequence_lengths=[6, 12, 24, 48],
        phase5=dict(losses=["L0", "L1", "L2", "L3"], representations_P0=["F0", "F1", "F2", "F3"],
                    representations_P1=["F4", "F5"]),
        complexity_orders=dict(architecture="parameters", length="L", phase5="(channels, loss rank L0<L1<L2<L3)",
                               final="(family class: momentum 0, linear 1, MLP 2, LSTM/GRU/TCN/Transformer 3; parameters)"),
        ridge=dict(alphas=[1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
                   variants=["RIDGE_DH", "RIDGE_L6", "RIDGE_L12", "RIDGE_SEQ", "RIDGE_DH_F3", "RIDGE_SEQ_F3", "RIDGE_SEQ_F2"]),
        momentum=["return_24h_rank", "return_168h_rank"],
        historical_benchmarks=["RIDGE_XSEC6", "MLP_XSEC_DL1", "EXEC_RANK"],
        reference=dict(TCN_REF_F0="TCN_L24_INPUT_REPRESENTATION_ABLATION runs A (5 seeds, historical recipe)",
                       TCN_REF_F1="ablation runs B"),
        economics=dict(simulator="TCN_L24_CAUSAL_EXECUTION_V1 via research.tcn_input_ablation.evaluate.simulate_fold",
                       layers=["STANDALONE", "SLEEVE", "PRODUCT"], product_weights=[0.669608, 0.330392],
                       sensitivity=dict(cost_one_way_bps=[0, 7.5, 15, 22.5, 30, 45], extra_delay_hours=[0, 1, 2, 6],
                                        turnover_budget_multiplier=[0.5, 1, 2])),
        final=dict(epochs="E* from the tuning folds", seeds=5, deployment_form="ENS5 (mean of per-hour z-scores)",
                   period_2026="2025-12-28 23:00 .. 2026-10-31 retrospective, never used for selection"),
        budget_hours=dict(P2=3, P3=9, P3_extra_seeds=2, P4_per_finalist=10, P4_tcn_limited=2, P5_per_finalist=6,
                          P8=10, final=3),
        regression_check="TCN M lr1e-3 F1 curve epoch 9 on w2 seed 0 within 0.002 IC of ablation B_s0 (0.0732)",
    )


def main():
    if (C.ART / "PROTOCOL_FREEZE.json").exists():
        raise SystemExit("already frozen")
    C.write_json(C.ART / "MODEL_CONFIGURATIONS.json", P.configurations_record())
    pj = C.write_json(C.ART / "EXPERIMENT_PROTOCOL.json", protocol_json())
    base = C.MAIN / "research" / "thesis_experimental_study"
    rec = dict(frozen_at_utc=__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
               protocol_json_sha256=C.sha(pj), protocol_md_sha256=C.sha(C.ART / "EXPERIMENT_PROTOCOL.md"),
               model_configurations_sha256=C.sha(C.ART / "MODEL_CONFIGURATIONS.json"),
               code_sha256={f"research/thesis_experimental_study/{f}": C.sha(base / f) for f in FROZEN_CODE},
               python=platform.python_version(), environment=C.env_record())
    C.write_json(C.ART / "PROTOCOL_FREEZE.json", rec)
    print(rec["protocol_json_sha256"])


if __name__ == "__main__":
    main()
