use anyhow::Result;
use polars::prelude::*;
use std::path::Path;

const TIMESTAMP_COLUMN: &str = "open_time";
const MILLIS_PER_HOUR: i64 = 3_600_000;
const PRICE_COLUMNS: [&str; 5] = ["open", "high", "low", "close", "rsi"];

pub struct MarketData {
    symbol: String,
    /// The names behind each column of `features`, in the order they were requested. Kept so a
    /// consumer can prove the matrix was built for its own contract: two different lists of the
    /// same length would otherwise scale and feed the wrong columns without any error.
    feature_cols: Vec<String>,
    timestamps: Vec<i64>,
    open: Vec<f64>,
    high: Vec<f64>,
    low: Vec<f64>,
    close: Vec<f64>,
    rsi: Vec<f64>,
    features: Vec<Vec<f32>>,
}

impl MarketData {
    pub fn load_parquet(path: impl AsRef<Path>, feature_cols: &[String]) -> Result<Self> {
        let path = path.as_ref();
        let symbol = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .ok_or_else(|| {
                anyhow::anyhow!("Cannot derive symbol from data path {}", path.display())
            })?
            .to_string();
        let file = std::fs::File::open(path)?;
        let mut reader = ParquetReader::new(file);
        let schema = reader.schema()?;
        let frame = reader
            .with_columns(Some(projection(&schema, feature_cols)))
            .finish()?;
        Self::from_frame(symbol, &frame, feature_cols)
    }

    fn from_frame(symbol: String, frame: &DataFrame, feature_cols: &[String]) -> Result<Self> {
        if feature_cols.is_empty() {
            anyhow::bail!("Feature columns must not be empty");
        }
        if frame.height() == 0 {
            anyhow::bail!("Market data frame is empty");
        }

        let timestamps = timestamps_millis(frame)?;
        if let Some((index, pair)) = timestamps
            .windows(2)
            .enumerate()
            .find(|(_, pair)| pair[1] <= pair[0])
        {
            anyhow::bail!(
                "Timestamps must be strictly increasing, but bar {} ({}) does not follow bar {} ({})",
                index + 1,
                pair[1],
                index,
                pair[0]
            );
        }

        let open = finite_column_as_f64(frame, "open")?;
        let high = finite_column_as_f64(frame, "high")?;
        let low = finite_column_as_f64(frame, "low")?;
        let close = finite_column_as_f64(frame, "close")?;
        let rsi = finite_column_as_f64(frame, "rsi")?;
        let features = feature_matrix(frame, feature_cols)?;

        Ok(Self {
            symbol,
            feature_cols: feature_cols.to_vec(),
            timestamps,
            open,
            high,
            low,
            close,
            rsi,
            features,
        })
    }

    pub fn slice_from_timestamp(&self, start_millis: i64) -> Result<Self> {
        let start = self
            .timestamps
            .partition_point(|value| *value < start_millis);
        if start >= self.timestamps.len() {
            anyhow::bail!(
                "No bars at or after timestamp {start_millis}, last available bar is {}",
                self.timestamps[self.timestamps.len() - 1]
            );
        }
        Ok(Self {
            symbol: self.symbol.clone(),
            feature_cols: self.feature_cols.clone(),
            timestamps: self.timestamps[start..].to_vec(),
            open: self.open[start..].to_vec(),
            high: self.high[start..].to_vec(),
            low: self.low[start..].to_vec(),
            close: self.close[start..].to_vec(),
            rsi: self.rsi[start..].to_vec(),
            features: self.features[start..].to_vec(),
        })
    }

    /// Drops every bar at or after `end_millis`. Half-open on purpose: together with
    /// `slice_from_timestamp` it reproduces the boundaries of `split_data` in
    /// `research/models/dataset.py`, where a bar exactly on the boundary belongs to the
    /// later split.
    pub fn slice_until_timestamp(&self, end_millis: i64) -> Result<Self> {
        let end = self.timestamps.partition_point(|value| *value < end_millis);
        if end == 0 {
            anyhow::bail!(
                "No bars before timestamp {end_millis}, first available bar is {}",
                self.timestamps[0]
            );
        }
        Ok(Self {
            symbol: self.symbol.clone(),
            feature_cols: self.feature_cols.clone(),
            timestamps: self.timestamps[..end].to_vec(),
            open: self.open[..end].to_vec(),
            high: self.high[..end].to_vec(),
            low: self.low[..end].to_vec(),
            close: self.close[..end].to_vec(),
            rsi: self.rsi[..end].to_vec(),
            features: self.features[..end].to_vec(),
        })
    }

    pub fn symbol(&self) -> &str {
        &self.symbol
    }

    pub fn len(&self) -> usize {
        self.timestamps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.timestamps.is_empty()
    }

    pub fn timestamps(&self) -> &[i64] {
        &self.timestamps
    }

    pub fn open(&self) -> &[f64] {
        &self.open
    }

    pub fn high(&self) -> &[f64] {
        &self.high
    }

    pub fn low(&self) -> &[f64] {
        &self.low
    }

    pub fn close(&self) -> &[f64] {
        &self.close
    }

    pub fn rsi(&self) -> &[f64] {
        &self.rsi
    }

    pub fn features(&self) -> &[Vec<f32>] {
        &self.features
    }

    pub fn feature_cols(&self) -> &[String] {
        &self.feature_cols
    }

    pub fn n_time_gaps(&self) -> usize {
        self.timestamps
            .windows(2)
            .filter(|pair| pair[1] - pair[0] != MILLIS_PER_HOUR)
            .count()
    }

    #[cfg(test)]
    pub(crate) fn from_columns(
        symbol: &str,
        open: Vec<f64>,
        close: Vec<f64>,
        rsi: Vec<f64>,
    ) -> Self {
        assert_eq!(open.len(), close.len(), "open and close lengths must match");
        assert_eq!(open.len(), rsi.len(), "open and rsi lengths must match");
        let n_bars = open.len();
        Self {
            symbol: symbol.to_string(),
            feature_cols: Vec::new(),
            timestamps: (0..n_bars as i64)
                .map(|bar| bar * MILLIS_PER_HOUR)
                .collect(),
            open,
            high: close.clone(),
            low: close.clone(),
            close,
            rsi,
            features: vec![Vec::new(); n_bars],
        }
    }
}

fn projection(schema: &ArrowSchema, feature_cols: &[String]) -> Vec<String> {
    let required = std::iter::once(TIMESTAMP_COLUMN)
        .chain(PRICE_COLUMNS)
        .map(str::to_string)
        .chain(feature_cols.iter().cloned());
    let mut names: Vec<String> = Vec::new();
    for name in required {
        if schema.contains(&name) && !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

fn series(frame: &DataFrame, name: &str) -> Result<Series> {
    let column = frame
        .column(name)
        .map_err(|_| anyhow::anyhow!("Market data is missing required column {name}"))?;
    Ok(column.as_materialized_series().clone())
}

fn timestamps_millis(frame: &DataFrame) -> Result<Vec<i64>> {
    let series = series(frame, TIMESTAMP_COLUMN)?;
    let millis = match series.dtype() {
        DataType::Datetime(_, time_zone) => {
            DataType::Datetime(TimeUnit::Milliseconds, time_zone.clone())
        }
        other => anyhow::bail!("Column {TIMESTAMP_COLUMN} must be a datetime, got {other}"),
    };
    let values = series.cast(&millis)?.cast(&DataType::Int64)?;
    let values = values.i64()?;
    if values.null_count() > 0 {
        anyhow::bail!(
            "Column {TIMESTAMP_COLUMN} contains {} null values",
            values.null_count()
        );
    }
    Ok(values.into_no_null_iter().collect())
}

fn finite_column_as_f64(frame: &DataFrame, name: &str) -> Result<Vec<f64>> {
    let series = series(frame, name)?.cast(&DataType::Float64)?;
    let values = series.f64()?;
    if values.null_count() > 0 {
        anyhow::bail!("Column {name} contains {} null values", values.null_count());
    }
    let values: Vec<f64> = values.into_no_null_iter().collect();
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        anyhow::bail!("Column {name} contains a non-finite value at bar {index}");
    }
    Ok(values)
}

fn feature_matrix(frame: &DataFrame, feature_cols: &[String]) -> Result<Vec<Vec<f32>>> {
    let mut matrix = vec![Vec::with_capacity(feature_cols.len()); frame.height()];
    for name in feature_cols {
        let series = series(frame, name)?.cast(&DataType::Float32)?;
        let values = series.f32()?;
        if values.null_count() > 0 {
            anyhow::bail!(
                "Feature column {name} contains {} null values",
                values.null_count()
            );
        }
        for (bar, (row, value)) in matrix
            .iter_mut()
            .zip(values.into_no_null_iter())
            .enumerate()
        {
            if !value.is_finite() {
                anyhow::bail!("Feature column {name} contains a non-finite value at bar {bar}");
            }
            row.push(value);
        }
    }
    Ok(matrix)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOUR: i64 = MILLIS_PER_HOUR;

    fn datetime_series(name: &str, millis: &[i64]) -> Series {
        Series::new(name.into(), millis.to_vec())
            .cast(&DataType::Datetime(TimeUnit::Milliseconds, None))
            .unwrap()
    }

    fn feature_names() -> Vec<String> {
        vec!["flag".to_string(), "signal_strength".to_string()]
    }

    fn valid_frame(n_bars: usize) -> DataFrame {
        let timestamps: Vec<i64> = (0..n_bars as i64).map(|bar| bar * HOUR).collect();
        let prices: Vec<f64> = (0..n_bars).map(|bar| 100.0 + bar as f64).collect();
        DataFrame::new_infer_height(vec![
            Series::new("signal_strength".into(), prices.clone()).into(),
            Series::new("open".into(), prices.clone()).into(),
            Series::new("high".into(), prices.clone()).into(),
            Series::new("low".into(), prices.clone()).into(),
            Series::new("close".into(), prices.clone()).into(),
            Series::new("rsi".into(), prices.clone()).into(),
            Series::new("flag".into(), vec![false; n_bars]).into(),
            datetime_series(TIMESTAMP_COLUMN, &timestamps).into(),
        ])
        .unwrap()
    }

    fn load(frame: &DataFrame) -> Result<MarketData> {
        MarketData::from_frame("BTCUSDT-1h".to_string(), frame, &feature_names())
    }

    #[test]
    fn from_frame_reads_prices_and_timestamps() {
        let market = load(&valid_frame(3)).unwrap();

        assert_eq!(market.symbol(), "BTCUSDT-1h");
        assert_eq!(market.len(), 3);
        assert!(!market.is_empty());
        assert_eq!(market.timestamps(), [0, HOUR, 2 * HOUR]);
        assert_eq!(market.open(), [100.0, 101.0, 102.0]);
        assert_eq!(market.high(), [100.0, 101.0, 102.0]);
        assert_eq!(market.low(), [100.0, 101.0, 102.0]);
        assert_eq!(market.close(), [100.0, 101.0, 102.0]);
        assert_eq!(market.rsi(), [100.0, 101.0, 102.0]);
    }

    #[test]
    fn feature_matrix_follows_requested_order_not_file_order() {
        let market = load(&valid_frame(2)).unwrap();

        assert_eq!(market.features(), [vec![0.0, 100.0], vec![0.0, 101.0]]);
    }

    #[test]
    fn the_requested_feature_columns_are_remembered_and_survive_slicing() {
        let market = load(&valid_frame(5)).unwrap();

        assert_eq!(market.feature_cols(), feature_names());
        assert_eq!(
            market
                .slice_from_timestamp(2 * HOUR)
                .unwrap()
                .feature_cols(),
            feature_names(),
            "a slice describes the same columns as the frame it came from"
        );
        assert_eq!(
            market
                .slice_until_timestamp(2 * HOUR)
                .unwrap()
                .feature_cols(),
            feature_names()
        );
    }

    #[test]
    fn boolean_features_become_zero_and_one() {
        let mut frame = valid_frame(2);
        frame
            .replace("flag", Series::new("flag".into(), vec![true, false]).into())
            .unwrap();

        let market = load(&frame).unwrap();

        assert_eq!(market.features()[0][0], 1.0);
        assert_eq!(market.features()[1][0], 0.0);
    }

    #[test]
    fn from_frame_accepts_gaps_in_the_hourly_grid() {
        let frame = DataFrame::new_infer_height(vec![
            Series::new("signal_strength".into(), vec![1.0, 2.0, 3.0]).into(),
            Series::new("open".into(), vec![1.0, 2.0, 3.0]).into(),
            Series::new("high".into(), vec![1.0, 2.0, 3.0]).into(),
            Series::new("low".into(), vec![1.0, 2.0, 3.0]).into(),
            Series::new("close".into(), vec![1.0, 2.0, 3.0]).into(),
            Series::new("rsi".into(), vec![1.0, 2.0, 3.0]).into(),
            Series::new("flag".into(), vec![false; 3]).into(),
            datetime_series(TIMESTAMP_COLUMN, &[0, HOUR, 12 * HOUR]).into(),
        ])
        .unwrap();

        let market = load(&frame).unwrap();

        assert_eq!(market.len(), 3);
        assert_eq!(market.n_time_gaps(), 1);
    }

    #[test]
    fn n_time_gaps_is_zero_on_a_contiguous_grid() {
        assert_eq!(load(&valid_frame(5)).unwrap().n_time_gaps(), 0);
    }

    #[test]
    fn slice_from_timestamp_keeps_bars_at_or_after_the_boundary() {
        let market = load(&valid_frame(5)).unwrap();

        let sliced = market.slice_from_timestamp(2 * HOUR).unwrap();

        assert_eq!(sliced.len(), 3);
        assert_eq!(sliced.timestamps(), [2 * HOUR, 3 * HOUR, 4 * HOUR]);
        assert_eq!(sliced.open(), [102.0, 103.0, 104.0]);
        assert_eq!(sliced.features()[0], vec![0.0, 102.0]);
        assert_eq!(sliced.symbol(), "BTCUSDT-1h");
    }

    #[test]
    fn slice_from_timestamp_rounds_up_to_the_next_bar() {
        let market = load(&valid_frame(5)).unwrap();

        let sliced = market.slice_from_timestamp(2 * HOUR - 1).unwrap();

        assert_eq!(sliced.timestamps()[0], 2 * HOUR);
    }

    #[test]
    fn slice_from_timestamp_rejects_a_boundary_past_the_last_bar() {
        let market = load(&valid_frame(5)).unwrap();

        assert!(market.slice_from_timestamp(5 * HOUR).is_err());
    }

    #[test]
    fn slice_until_timestamp_excludes_the_boundary_bar() {
        let market = load(&valid_frame(5)).unwrap();

        let sliced = market.slice_until_timestamp(3 * HOUR).unwrap();

        assert_eq!(sliced.timestamps(), [0, HOUR, 2 * HOUR]);
        assert_eq!(sliced.open(), [100.0, 101.0, 102.0]);
        assert_eq!(sliced.features()[2], vec![0.0, 102.0]);
        assert_eq!(sliced.symbol(), "BTCUSDT-1h");
    }

    #[test]
    fn slice_until_timestamp_rejects_a_boundary_at_or_before_the_first_bar() {
        let market = load(&valid_frame(5)).unwrap();

        assert!(market.slice_until_timestamp(0).is_err());
        assert!(market.slice_until_timestamp(-1).is_err());
    }

    #[test]
    fn the_two_slices_compose_into_a_half_open_window() {
        let market = load(&valid_frame(10)).unwrap();

        let window = market
            .slice_from_timestamp(3 * HOUR)
            .unwrap()
            .slice_until_timestamp(7 * HOUR)
            .unwrap();

        // Exactly like split_data: the lower bound is included, the upper one is not.
        assert_eq!(
            window.timestamps(),
            [3 * HOUR, 4 * HOUR, 5 * HOUR, 6 * HOUR]
        );
    }

    type FrameCorruptor = fn(&mut DataFrame);

    fn drop_price_column(frame: &mut DataFrame) {
        frame.drop_in_place("close").unwrap();
    }

    fn drop_feature_column(frame: &mut DataFrame) {
        frame.drop_in_place("flag").unwrap();
    }

    fn drop_timestamp_column(frame: &mut DataFrame) {
        frame.drop_in_place(TIMESTAMP_COLUMN).unwrap();
    }

    fn make_timestamps_non_monotonic(frame: &mut DataFrame) {
        frame
            .replace(
                TIMESTAMP_COLUMN,
                datetime_series(TIMESTAMP_COLUMN, &[0, 2 * HOUR, HOUR]).into(),
            )
            .unwrap();
    }

    fn duplicate_timestamps(frame: &mut DataFrame) {
        frame
            .replace(
                TIMESTAMP_COLUMN,
                datetime_series(TIMESTAMP_COLUMN, &[0, HOUR, HOUR]).into(),
            )
            .unwrap();
    }

    fn make_timestamps_an_integer_column(frame: &mut DataFrame) {
        frame
            .replace(
                TIMESTAMP_COLUMN,
                Series::new(TIMESTAMP_COLUMN.into(), vec![0i64, HOUR, 2 * HOUR]).into(),
            )
            .unwrap();
    }

    fn insert_nan_price(frame: &mut DataFrame) {
        frame
            .replace(
                "close",
                Series::new("close".into(), vec![1.0, f64::NAN, 3.0]).into(),
            )
            .unwrap();
    }

    fn insert_infinite_rsi(frame: &mut DataFrame) {
        frame
            .replace(
                "rsi",
                Series::new("rsi".into(), vec![1.0, f64::INFINITY, 3.0]).into(),
            )
            .unwrap();
    }

    fn insert_nan_feature(frame: &mut DataFrame) {
        frame
            .replace(
                "signal_strength",
                Series::new("signal_strength".into(), vec![1.0, f64::NAN, 3.0]).into(),
            )
            .unwrap();
    }

    fn insert_null_price(frame: &mut DataFrame) {
        frame
            .replace(
                "open",
                Series::new("open".into(), vec![Some(1.0), None, Some(3.0)]).into(),
            )
            .unwrap();
    }

    #[test]
    fn from_frame_rejects_invalid_frames() {
        let cases: [(&str, FrameCorruptor); 10] = [
            ("missing price column", drop_price_column),
            ("missing feature column", drop_feature_column),
            ("missing timestamp column", drop_timestamp_column),
            ("non-monotonic timestamps", make_timestamps_non_monotonic),
            ("duplicate timestamps", duplicate_timestamps),
            (
                "timestamps are not a datetime",
                make_timestamps_an_integer_column,
            ),
            ("nan price", insert_nan_price),
            ("infinite rsi", insert_infinite_rsi),
            ("nan feature", insert_nan_feature),
            ("null price", insert_null_price),
        ];

        for (case_name, corrupt) in cases {
            let mut frame = valid_frame(3);
            corrupt(&mut frame);

            assert!(load(&frame).is_err(), "case should fail: {case_name}");
        }
    }

    #[test]
    fn from_frame_rejects_empty_inputs() {
        assert!(
            load(&valid_frame(0)).is_err(),
            "case should fail: empty frame"
        );
        assert!(
            MarketData::from_frame("BTCUSDT-1h".to_string(), &valid_frame(3), &[]).is_err(),
            "case should fail: empty feature columns"
        );
    }

    #[test]
    #[ignore = "requires data/labeled/BTCUSDT-1h.parquet"]
    fn loads_the_real_labeled_parquet() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let bundle = crate::bundle::Bundle::load(repo_root.join("artifacts/bundles/BTCUSDT-1h"))
            .expect("bundle should load");
        let path = repo_root.join("data/labeled/BTCUSDT-1h.parquet");

        let market = MarketData::load_parquet(&path, &bundle.card.feature_cols).unwrap();

        assert_eq!(market.symbol(), "BTCUSDT-1h");
        assert_eq!(market.len(), 61_113);
        assert_eq!(market.features()[0].len(), bundle.card.feature_cols.len());
        assert_eq!(market.timestamps()[0], 1_546_905_600_000); // 2019-01-08T00:00:00Z
        assert_eq!(market.n_time_gaps(), 21);

        let test_split = market.slice_from_timestamp(1_704_067_200_000).unwrap(); // 2024-01-01T00:00:00Z
        assert_eq!(test_split.len(), 17_520);
        assert_eq!(test_split.n_time_gaps(), 0);
        assert_eq!(test_split.timestamps()[167], 1_704_668_400_000); // 2024-01-07T23:00:00Z
        assert_eq!(test_split.timestamps()[168], 1_704_672_000_000); // 2024-01-08T00:00:00Z

        // Validation split, matching split_data: [2023-01-01, 2024-01-01). Two bars short of
        // a full year because of the three-hour gap on 2023-03-24.
        let validation_split = market
            .slice_from_timestamp(1_672_531_200_000)
            .unwrap()
            .slice_until_timestamp(1_704_067_200_000)
            .unwrap();
        assert_eq!(validation_split.len(), 8_758);
        assert_eq!(validation_split.n_time_gaps(), 1);
        assert_eq!(validation_split.timestamps()[0], 1_672_531_200_000); // 2023-01-01T00:00:00Z
        assert!(
            validation_split.timestamps()[validation_split.len() - 1] < 1_704_067_200_000,
            "the test split's first bar must not leak into validation"
        );
    }
}
