use anyhow::{Context, Result};
use engine::market::MarketData;
use engine::report::format_timestamp;
use std::path::{Path, PathBuf};
use std::process::Command;

const TEST_START: &str = "2024-01-01";
const TEST_START_MILLIS: i64 = 1_704_067_200_000;
const PER_SIDE: f64 = 0.0015;
const STRATEGIES: [&str; 4] = [
    "buy_and_hold",
    "lstm_0.45_0.55",
    "rsi_30_70",
    "sma_crossover_24_168",
];

/// Drives the real binary end to end, then checks the properties that no single module can
/// check on its own: that all four strategies were scored over exactly the same bars, that the
/// accounting matches a hand-computable figure, and that a rerun is byte-identical.
#[test]
#[ignore = "requires an exported bundle and its labeled parquet"]
fn the_cli_scores_every_strategy_over_one_shared_window() -> Result<()> {
    let bundle_dir = bundle_dir()?;
    let symbol = bundle_dir
        .file_name()
        .and_then(|name| name.to_str())
        .context("Bundle directory has no name")?
        .to_string();
    let data_path = data_dir()?.join(format!("{symbol}.parquet"));
    if !data_path.is_file() {
        anyhow::bail!(
            "No labeled parquet at {}. Run the pipeline or set ENGINE_DATA_DIR.",
            data_path.display()
        );
    }

    let first_out = scratch_dir("run-1")?;
    let second_out = scratch_dir("run-2")?;
    run_cli(&bundle_dir, &data_path, &first_out)?;
    run_cli(&bundle_dir, &data_path, &second_out)?;

    let reports = first_out.join(&symbol);
    let market = MarketData::load_parquet(&data_path, &["rsi".to_string()])?
        .slice_from_timestamp(TEST_START_MILLIS)?;

    check_shared_window(&reports, &market)?;
    check_buy_and_hold_accounting(&reports, &market)?;
    check_equity_curves(&reports, &market)?;
    check_reruns_are_identical(&reports, &second_out.join(&symbol))?;

    Ok(())
}

/// Every strategy must cover the same bars: the runner starts execution at the slowest
/// warm-up, so a range difference would mean one strategy was scored on a longer history.
fn check_shared_window(reports: &Path, market: &MarketData) -> Result<()> {
    let mut windows = Vec::new();
    for strategy in STRATEGIES {
        let report = read_json(&reports.join(format!("{strategy}.json")))?;
        windows.push((
            strategy,
            report["config"]["first_execution_index"]
                .as_u64()
                .context("first_execution_index")? as usize,
            report["config"]["first_execution_time"]
                .as_str()
                .unwrap_or("")
                .to_string(),
            report["config"]["last_execution_time"]
                .as_str()
                .unwrap_or("")
                .to_string(),
            report["metrics"]["n_bars"].as_u64().context("n_bars")? as usize,
        ));
    }

    let expected_first = 168;
    let expected_bars = market.len() - expected_first - 1;
    for (strategy, first_index, first_time, last_time, n_bars) in &windows {
        assert_eq!(
            *first_index, expected_first,
            "{strategy}: the slowest warm-up is SMA(168), so execution must start at bar 168"
        );
        assert_eq!(
            *first_time,
            format_timestamp(market.timestamps()[expected_first])?,
            "{strategy}: first executed bar"
        );
        assert_eq!(
            *last_time,
            format_timestamp(market.timestamps()[market.len() - 2])?,
            "{strategy}: the last bar cannot be executed, so the range ends one bar earlier"
        );
        assert_eq!(*n_bars, expected_bars, "{strategy}: executed bar count");
    }
    Ok(())
}

/// Buy&hold is the one strategy whose result can be written down by hand: hold from the first
/// executed open to the last available open, paying one side of cost and nothing else.
fn check_buy_and_hold_accounting(reports: &Path, market: &MarketData) -> Result<()> {
    let report = read_json(&reports.join("buy_and_hold.json"))?;
    let metrics = &report["metrics"];

    let entry = market.open()[168];
    let exit = market.open()[market.len() - 1];
    let expected = (1.0 - PER_SIDE) * exit / entry - 1.0;
    let actual = metrics["total_return"].as_f64().context("total_return")?;

    assert!(
        (actual - expected).abs() < 1e-9,
        "buy_and_hold total_return: expected {expected}, got {actual}"
    );
    assert_eq!(metrics["n_trades"], 1);
    assert_eq!(metrics["exposure"], 1.0);
    assert_eq!(metrics["turnover"], 1.0);
    assert_eq!(
        metrics["sharpe"], metrics["sharpe_in_market"],
        "a strategy that never leaves the market cannot have two different Sharpe ratios"
    );
    assert_eq!(report["n_time_gaps"], 0);
    Ok(())
}

fn check_equity_curves(reports: &Path, market: &MarketData) -> Result<()> {
    let expected_bars = market.len() - 169;
    let expected_first = format_timestamp(market.timestamps()[168])?;

    for strategy in STRATEGIES {
        let path = reports.join(format!("{strategy}_equity.csv"));
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("Reading {}", path.display()))?;
        let mut rows = text.lines();

        assert_eq!(
            rows.next().context("header")?,
            "timestamp,position,bar_return,equity"
        );
        let rows: Vec<&str> = rows.collect();
        assert_eq!(rows.len(), expected_bars, "{strategy}: row count");
        assert!(
            rows[0].starts_with(&expected_first),
            "{strategy}: first row must start at {expected_first}, got {}",
            rows[0]
        );

        for row in &rows {
            let mut fields = row.split(',');
            let position: f64 = fields.nth(1).context("position")?.parse()?;
            let equity: f64 = fields.nth(1).context("equity")?.parse()?;
            assert!(
                (0.0..=1.0).contains(&position),
                "{strategy}: long-only, fixed sizing means every position is 0 or 1, got {position}"
            );
            assert!(
                equity.is_finite() && equity > 0.0,
                "{strategy}: equity must stay positive and finite, got {equity}"
            );
        }
    }
    Ok(())
}

/// Two runs over the same inputs must produce the same bytes, or no result in the thesis can
/// be reproduced from the recorded configuration.
fn check_reruns_are_identical(first: &Path, second: &Path) -> Result<()> {
    for strategy in STRATEGIES {
        for file_name in [format!("{strategy}.json"), format!("{strategy}_equity.csv")] {
            assert_eq!(
                std::fs::read(first.join(&file_name))?,
                std::fs::read(second.join(&file_name))?,
                "{file_name} differs between two runs"
            );
        }
    }
    Ok(())
}

/// A one-by-one grid must reproduce the plain backtest exactly. The sweep computes the
/// forward pass once and re-bands it; if that reuse were wrong, every swept number in the
/// thesis would be wrong with it, and nothing else would notice.
#[test]
#[ignore = "requires an exported bundle and its labeled parquet"]
fn a_single_point_sweep_reproduces_the_plain_backtest() -> Result<()> {
    let bundle_dir = bundle_dir()?;
    let symbol = bundle_dir
        .file_name()
        .and_then(|name| name.to_str())
        .context("Bundle directory has no name")?
        .to_string();
    let data_path = data_dir()?.join(format!("{symbol}.parquet"));
    let out = scratch_dir("sweep-invariant")?;

    let status = Command::new(env!("CARGO_BIN_EXE_engine"))
        .args(["backtest", "--bundle"])
        .arg(&bundle_dir)
        .arg("--data")
        .arg(&data_path)
        .arg("--out")
        .arg(&out)
        .args([
            "--test-start",
            TEST_START,
            "--p-hi",
            "0.55",
            "--p-lo",
            "0.45",
        ])
        .status()?;
    anyhow::ensure!(status.success(), "engine backtest exited with {status}");

    let status = Command::new(env!("CARGO_BIN_EXE_engine"))
        .args(["sweep", "--bundle"])
        .arg(&bundle_dir)
        .arg("--data")
        .arg(&data_path)
        .arg("--out")
        .arg(&out)
        .args([
            "--test-start",
            TEST_START,
            "--p-hi-grid",
            "0.55",
            "--p-lo-grid",
            "0.45",
        ])
        .status()?;
    anyhow::ensure!(status.success(), "engine sweep exited with {status}");

    let reports = out.join(&symbol);
    let plain = read_json(&reports.join("lstm_0.45_0.55.json"))?;
    let swept = read_json(&reports.join("sweep.json"))?;

    assert_eq!(swept["grid"].as_array().context("grid")?.len(), 1);
    assert_eq!(
        swept["grid"][0]["metrics"], plain["metrics"],
        "a single-point sweep must reproduce the backtest metric for metric"
    );
    // Matches the order `sweep_command` constructs baselines in: BuyHold, SmaCrossover,
    // RsiThreshold. The brief listed rsi before sma_crossover, which does not match that
    // construction order and made this assertion fail; corrected here.
    for (index, strategy) in ["buy_and_hold", "sma_crossover_24_168", "rsi_30_70"]
        .iter()
        .enumerate()
    {
        let baseline = read_json(&reports.join(format!("{strategy}.json")))?;
        assert_eq!(swept["baselines"][index]["strategy"], *strategy);
        assert_eq!(swept["baselines"][index]["metrics"], baseline["metrics"]);
    }
    Ok(())
}

fn run_cli(bundle: &Path, data: &Path, out: &Path) -> Result<()> {
    let status = Command::new(env!("CARGO_BIN_EXE_engine"))
        .arg("backtest")
        .arg("--bundle")
        .arg(bundle)
        .arg("--data")
        .arg(data)
        .arg("--out")
        .arg(out)
        .arg("--test-start")
        .arg(TEST_START)
        .status()
        .context("Running the engine binary")?;
    if !status.success() {
        anyhow::bail!("engine backtest exited with {status}");
    }
    Ok(())
}

fn read_json(path: &Path) -> Result<serde_json::Value> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("Reading {}", path.display()))?;
    Ok(serde_json::from_str(&text)?)
}

fn bundle_dir() -> Result<PathBuf> {
    if let Ok(dir) = std::env::var("ENGINE_BUNDLE_DIR") {
        let dir = PathBuf::from(dir);
        if !dir.is_dir() {
            anyhow::bail!("ENGINE_BUNDLE_DIR is not a directory: {}", dir.display());
        }
        return Ok(dir);
    }

    let root = repo_root().join("artifacts/bundles");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root)
        .with_context(|| format!("Reading {}", root.display()))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_dir())
        .collect();
    dirs.sort();
    dirs.into_iter()
        .next()
        .with_context(|| format!("No bundles in {}", root.display()))
}

fn data_dir() -> Result<PathBuf> {
    match std::env::var("ENGINE_DATA_DIR") {
        Ok(dir) => Ok(PathBuf::from(dir)),
        Err(_) => Ok(repo_root().join("data/labeled")),
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the engine crate always sits inside the repository")
        .to_path_buf()
}

fn scratch_dir(name: &str) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("engine-backtest-{name}"));
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    Ok(dir)
}
