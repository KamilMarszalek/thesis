# AGENTS.md

Permanent instructions for coding agents working in the thesis research workspace (`research/*` branches).
For project overview and historical decision logs, see `README.md`, `docs/decisions.md`, `docs/thesis/`, and `research_reports/`.

## 1. Research Scope and Repository Boundaries

- This repository is for data acquisition and validation, predictive model research, training, ablations, historical backtesting, strategy/execution studies, statistical and economic analysis, methodological audits, experiment protocols/artifacts, and thesis drafting inputs.
- Preserve existing top-level directory roles—do not invent new layouts without concrete need:
  - `research/` — research modules, experiment runners (`research/scripts/`), tests (`research/tests/`), and frozen vendored references (`research/vendor_frozen/`).
  - `configs/` — experiment configs; `engine/` — legacy Rust backtest engine.
  - `data/` — read-only raw archives (`data/raw/`) and derived datasets (`data/processed/`, etc., gitignored).
  - `artifacts/` — experiment runs, frozen protocols, and audit evidence (e.g., `THESIS_EXPERIMENTAL_STUDY/`, `PORTFOLIO_EXECUTION_STUDY/`, `THESIS_EXPERIMENTAL_STUDY/followup/forward_shadow/`).
  - `docs/` — `docs/decisions.md` (tracked methodology log) and `docs/thesis/` (system state, validation, exclusion, and retraining reports); `research_reports/` (historical syntheses).
- **Separate workspaces:** the production engineering system lives on the `main` branch in its own checkout (`crypto-quant-main`)—never place experimental scripts or reports there; thesis LaTeX sources live externally (`WUT_Thesis`, read-only unless explicitly instructed).

## 2. Scientific Integrity (Hard Rules)

- Scientific correctness and reproducibility always outrank attractive results.
- Never fabricate, cherry-pick, selectively omit, or misrepresent experimental outcomes.
- Never tune or adapt a methodology to reach a predetermined conclusion, and never change success criteria after inspecting evaluation results.
- Negative and inconclusive results are valid findings; report material limitations and methodological weaknesses explicitly.
- Clearly distinguish verified facts, hypotheses, assumptions, and interpretations.
- Never claim statistical significance without the corresponding test; never treat a lack of significance as proof of equivalence.
- Preserve evidence of failed experiments and methodological corrections. When an error impacts prior results, identify all dependent experiments and mark them as requiring re-validation or re-execution—never hide an error by deleting its record.

## 3. Experimental Protocols and Reproducibility

- Define a clear protocol before running substantive experiments: research question, data sources and time ranges, train/validation/evaluation periods, model and strategy configurations, random seeds, benchmarks, evaluation metrics, selection criteria, statistical analysis procedure, and stopping conditions.
- Distinguish exploratory work from confirmatory work. For confirmatory studies or configuration selection, freeze the protocol before inspecting results.
- Never edit a frozen protocol in place; introduce a new, explicitly versioned protocol documenting what changed, why, and when.
- Link every result to its code version/commit, configuration, data version, checkpoint, random seed, evaluation period, and output artifacts. Use manifests and SHA-256 digests where needed to verify data and artifact identity.
- Do not equate fixed random seeds with guaranteed bitwise training reproducibility (especially across GPU/cuDNN or environment differences).

## 4. Data Integrity and Strict Causality (Hard Rules)

- Never overwrite or patch raw archives (`data/raw/`) in place; corrections must produce new, identifiable derived artifacts.
- Never use information unavailable at the decision timestamp; preserve point-in-time instrument eligibility; never infer historical availability from the final symbol list.
- Distinguish observation time, bar close time, publication time, and retrieval time; do not equate nominal simulation-clock causality with proven historical exchange-data availability.
- Never use purely random splits for time series.
- Fit learned preprocessing parameters strictly on the appropriate training split.
- Point-in-time cross-sectional transformations and causal rolling statistics may use observations available at the corresponding decision timestamp.
- Never fit preprocessing parameters on the full sample when this introduces evaluation leakage.
- Purge training samples whose labels depend on observations inside the evaluation period; never use future execution availability to qualify earlier predictions.
- When universe changes affect cross-sectional features, betas, ranks, or labels, recompute all dependent quantities rather than merely dropping excluded rows.
- Verify causality by truncating and perturbing both future observations and future symbol sets.

## 5. Evaluation Methodology

- Strictly distinguish: training, validation, historical model selection, retrospective evaluation, unseen historical holdout, and prospective evaluation.
- A previously inspected period cannot become an independent test set again after changing a model or freezing a new protocol; an elapsed holdout is not a prospective experiment.
- Never use final evaluation results to tune hyperparameters, thresholds, architecture, or allocations unless the protocol explicitly assigns that role.
- Compare models on controlled, common samples; hold all other conditions constant when isolating a single mechanism.
- Explicitly separate: predictive quality vs economic performance; single-checkpoint results vs multi-seed averages vs ensembles; target weights vs realized simulated holdings; model changes vs execution changes; additive vs compounded returns; backtesting vs paper trading vs real exchange execution.
- Account for autocorrelation, overlapping horizons, and multiple comparisons in statistical analysis.
- Never promise or force a target Sharpe, Rank IC, return, or other metric.

## 6. Artifact Management

- Never overwrite historical checkpoints, experiment configs, evaluation results, frozen protocols (including `FORWARD-SHADOW-1`), manifests, or audit reports.
- Give new runs unambiguous identifiers and preserve end-to-end provenance across data, training, predictions, simulation, and reports.
- Label artifacts generated from flawed data or logic clearly and never cite them as current evidence of validity.
- Reuse verified intermediate artifacts instead of duplicating large datasets; respect `.gitignore` and do not commit bulk data, intermediate checkpoints, or mass experiment dumps unless repo policy explicitly tracks them.

## 7. Resource Management

- Check available CPU, GPU/VRAM, RAM, and disk space before starting expensive jobs; never run competing GPU training jobs concurrently on the same device.
- Prefer reproducible runners, resumable jobs, explicit run manifests, reuse of verified intermediates, and incremental result persistence.
- Do not repeat expensive runs when inputs, code, and configuration are demonstrably identical; do not expand experiment scope or launch open-ended optimization without explicit instruction.
- Multi-run programs must keep a persistent progress registry so interrupted sessions can resume; never mark planned or unexecuted runs as complete.

## 8. Relationship with the Production System

- Reuse the production computational logic (`quant/` on `main`) whenever feasible; avoid independent, divergent re-implementations without explicit research justification.
- Experimental variants remain in this repository and are never promoted automatically to `main`.
- Promotion to the production repository requires a clear rationale, methodological validation, regression tests, architectural compatibility review, and explicit user decision.
- Keep clear distinctions between deployed production code, research candidates, and future proposals.

## 9. Thesis-Related Documentation

- Keep all thesis inputs consistent with verified results and the actual system state, respecting the thesis structure (`WUT_Thesis`):
  - Chapter 2: theoretical foundations; Chapter 3: system design and formal method definitions; Chapter 4: implementation and technical validation; Chapter 5: experimental methodology, results, and analysis; Chapter 6: conclusions and limitations.
- Support concise, logical, reproducible scientific writing: exclude dead-end experimental history from main thesis prose unless scientifically meaningful, while retaining full audit trails in research artifacts. Prefer clear descriptive names over internal experiment IDs.
- Never mix checkpoints or evaluation periods, attribute historical metrics of another variant to the current system, fabricate citations, or state unverified hypotheses as conclusions.
- Never modify external LaTeX sources (`WUT_Thesis`) without explicit instruction.

## 10. Code Style, Checks, and Git Safety

- **Style (preferences):** keep research code correct, readable, and reproducible; do not force production-level abstraction onto simple experiment scripts.
- **Verified checks** (run what matches touched files; honestly report passed, failed, skipped, or unavailable):
  - Python research (repository root): `uv run ruff format --check research`, `uv run ruff check research`, `uv run pytest` (or targeted paths under `research/tests/`).
  - Legacy Rust engine (`engine/`, only if modified): `cargo fmt --check`, `cargo clippy --locked --all-targets --all-features -- -D warnings`, `cargo test --locked --lib --bins`.
- **Git safety (hard prohibitions):**
  - Never run `git add`, `git commit`, `git push`, `git merge`, or create tags or pull requests unless explicitly requested.
  - Never overwrite or discard unrelated user changes, never modify frozen archives in place, and never run destructive Git operations.
  - Preserve historical experiment branches and worktrees; leave changes unstaged for user review.
