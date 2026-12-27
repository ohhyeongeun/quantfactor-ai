//! CSV/JSON custom equity panel loader and dataset exporter.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::json;

use crate::linalg::{mean, std_dev, Matrix};
use crate::types::MarketDataset;

/// Load a long-format panel CSV into a `MarketDataset`.
///
/// Required columns: `date`, `ticker`, `close`.
/// Optional columns: `name`, `sector`, `market_cap`, `adv_usd`, and any single-factor raw metric columns.
pub fn load_custom_csv<P: AsRef<Path>>(csv_path: P) -> Result<MarketDataset, String> {
    let path = csv_path.as_ref();
    let content = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read CSV file {}: {}", path.display(), e))?;
    // Strip UTF-8 BOM if present
    let content = content.strip_prefix('\u{feff}').unwrap_or(&content);

    let mut reader = csv::ReaderBuilder::new()
        .trim(csv::Trim::All)
        .from_reader(content.as_bytes());

    let headers: Vec<String> = reader
        .headers()
        .map_err(|e| format!("Failed to parse CSV headers: {}", e))?
        .iter()
        .map(|h| h.trim().to_string())
        .collect();

    let header_idx: HashMap<String, usize> = headers
        .iter()
        .enumerate()
        .map(|(i, h)| (h.clone(), i))
        .collect();

    for req in ["date", "ticker", "close"] {
        if !header_idx.contains_key(req) {
            return Err(format!("CSV missing required column: {}", req));
        }
    }

    let mut records: Vec<csv::StringRecord> = Vec::new();
    for rec in reader.records() {
        let rec = rec.map_err(|e| format!("CSV row parse error: {}", e))?;
        records.push(rec);
    }
    if records.is_empty() {
        return Err(format!("CSV file is empty: {}", path.display()));
    }

    let date_col = header_idx["date"];
    let ticker_col = header_idx["ticker"];
    let close_col = header_idx["close"];
    let name_col = header_idx.get("name").copied();
    let sector_col = header_idx.get("sector").copied();
    let mcap_col = header_idx.get("market_cap").copied();
    let adv_col = header_idx.get("adv_usd").copied();

    let mut date_set = BTreeSet::new();
    let mut ticker_set = BTreeSet::new();
    for rec in &records {
        date_set.insert(rec.get(date_col).unwrap_or("").trim().to_string());
        ticker_set.insert(rec.get(ticker_col).unwrap_or("").trim().to_string());
    }

    let dates: Vec<String> = date_set.into_iter().collect();
    let tickers: Vec<String> = ticker_set.into_iter().collect();
    let d_idx: HashMap<&str, usize> = dates.iter().enumerate().map(|(i, d)| (d.as_str(), i)).collect();
    let t_idx: HashMap<&str, usize> = tickers.iter().enumerate().map(|(i, t)| (t.as_str(), i)).collect();

    let t_len = dates.len();
    let n_len = tickers.len();

    let mut prices = Matrix::full(t_len, n_len, f64::NAN);
    let mut market_cap = Matrix::full(t_len, n_len, 10.0);
    let mut adv_usd = Matrix::full(t_len, n_len, 25.0);
    let mut names_map: HashMap<String, String> = HashMap::new();
    let mut sectors_map: HashMap<String, String> = HashMap::new();

    let meta_cols = ["date", "ticker", "name", "sector", "close", "market_cap", "adv_usd"];
    let metric_cols: Vec<(String, usize)> = headers
        .iter()
        .enumerate()
        .filter(|(_, h)| !meta_cols.contains(&h.as_str()))
        .map(|(i, h)| (h.clone(), i))
        .collect();

    let mut raw_metrics: BTreeMap<String, Matrix> = metric_cols
        .iter()
        .map(|(c, _)| (c.clone(), Matrix::full(t_len, n_len, f64::NAN)))
        .collect();

    for rec in &records {
        let d_str = rec.get(date_col).unwrap_or("").trim();
        let tk_str = rec.get(ticker_col).unwrap_or("").trim();
        let ti = d_idx[d_str];
        let ni = t_idx[tk_str];

        names_map.entry(tk_str.to_string()).or_insert_with(|| {
            name_col
                .and_then(|c| rec.get(c))
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .unwrap_or(tk_str)
                .to_string()
        });
        sectors_map.entry(tk_str.to_string()).or_insert_with(|| {
            sector_col
                .and_then(|c| rec.get(c))
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .unwrap_or("General")
                .to_string()
        });

        if let Some(val_str) = rec.get(close_col) {
            if let Ok(v) = val_str.trim().parse::<f64>() {
                prices[(ti, ni)] = v;
            }
        }
        if let Some(c) = mcap_col {
            if let Some(val_str) = rec.get(c) {
                if let Ok(v) = val_str.trim().parse::<f64>() {
                    market_cap[(ti, ni)] = v;
                }
            }
        }
        if let Some(c) = adv_col {
            if let Some(val_str) = rec.get(c) {
                if let Ok(v) = val_str.trim().parse::<f64>() {
                    adv_usd[(ti, ni)] = v;
                }
            }
        }
        for (mc, col_i) in &metric_cols {
            if let Some(val_str) = rec.get(*col_i) {
                let s = val_str.trim();
                if !s.is_empty() {
                    if let Ok(v) = s.parse::<f64>() {
                        raw_metrics.get_mut(mc).unwrap()[(ti, ni)] = v;
                    }
                }
            }
        }
    }

    // Forward-fill missing prices after listing only. Pre-listing prices
    // stay NaN: backfilling them with the first traded price would leak
    // future information into the backtest (look-ahead bias).
    for j in 0..n_len {
        for i in 1..t_len {
            if prices[(i, j)].is_nan() && !prices[(i - 1, j)].is_nan() {
                prices[(i, j)] = prices[(i - 1, j)];
            }
        }
    }

    let mut returns = Matrix::zeros(t_len, n_len);
    for t in 1..t_len {
        for j in 0..n_len {
            let (cur, prev) = (prices[(t, j)], prices[(t - 1, j)]);
            // No return before/without a prior traded price (incl. the
            // listing month itself).
            returns[(t, j)] = if cur.is_nan() || prev.is_nan() {
                0.0
            } else {
                cur / prev.max(1e-8) - 1.0
            };
        }
    }

    if !raw_metrics.contains_key("mom_12_1") {
        let mut mom = Matrix::zeros(t_len, n_len);
        for t in 12..t_len {
            for j in 0..n_len {
                mom[(t, j)] = prices[(t - 1, j)] / prices[(t - 12, j)].max(1e-8) - 1.0;
            }
        }
        raw_metrics.insert("mom_12_1".into(), mom);
    }

    if !raw_metrics.contains_key("hist_vol") {
        let mut hvol = Matrix::full(t_len, n_len, 0.25);
        for t in 3..t_len {
            let w0 = t.saturating_sub(11);
            for j in 0..n_len {
                let win: Vec<f64> = (w0..=t).map(|k| returns[(k, j)]).collect();
                hvol[(t, j)] = std_dev(&win, 0) * 12.0_f64.sqrt();
            }
        }
        raw_metrics.insert("hist_vol".into(), hvol);
    }

    if !raw_metrics.contains_key("market_cap") {
        raw_metrics.insert("market_cap".into(), market_cap.clone());
    }

    let mut cap_w = Matrix::zeros(t_len, n_len);
    for t in 0..t_len {
        let s: f64 = market_cap.row(t).iter().sum::<f64>().max(1e-8);
        for j in 0..n_len {
            cap_w[(t, j)] = market_cap[(t, j)] / s;
        }
    }
    let mut benchmark_returns = vec![0.0; t_len];
    if t_len > 0 {
        benchmark_returns[0] = mean(returns.row(0));
    }
    for t in 1..t_len {
        let mut s = 0.0;
        for j in 0..n_len {
            s += cap_w[(t - 1, j)] * returns[(t, j)];
        }
        benchmark_returns[t] = s;
    }

    let mut bm_vol = Vec::with_capacity(t_len);
    for t in 0..t_len {
        if t >= 2 {
            let w0 = t.saturating_sub(5);
            bm_vol.push(std_dev(&benchmark_returns[w0..=t], 0) * 12.0_f64.sqrt() * 100.0);
        } else {
            bm_vol.push(16.0);
        }
    }

    let mut macro_series = BTreeMap::new();
    macro_series.insert("gdp_growth".into(), vec![2.0; t_len]);
    macro_series.insert("inflation".into(), vec![2.2; t_len]);
    macro_series.insert("rate_level".into(), vec![3.0; t_len]);
    macro_series.insert(
        "credit_spread".into(),
        bm_vol.iter().map(|&v| (v / 10.0).clamp(0.8, 5.0)).collect(),
    );
    macro_series.insert(
        "vix".into(),
        bm_vol.iter().map(|&v| v.clamp(10.0, 65.0)).collect(),
    );

    let names = tickers.iter().map(|tk| names_map[tk].clone()).collect();
    let sectors = tickers.iter().map(|tk| sectors_map[tk].clone()).collect();

    Ok(MarketDataset {
        dates,
        tickers,
        names,
        sectors,
        prices,
        returns,
        benchmark_returns,
        market_cap,
        adv_usd,
        raw_metrics,
        macro_series,
        true_regimes: None,
    })
}

/// Export dataset summary metadata to JSON.
pub fn export_dataset_json<P: AsRef<Path>>(
    dataset: &MarketDataset,
    output_path: P,
) -> Result<PathBuf, String> {
    let path = output_path.as_ref().to_path_buf();
    let payload = json!({
        "n_periods": dataset.n_periods(),
        "n_assets": dataset.n_assets(),
        "date_range": [
            dataset.dates.first().cloned().unwrap_or_default(),
            dataset.dates.last().cloned().unwrap_or_default()
        ],
        "tickers": dataset.tickers,
        "sectors": dataset.sectors,
        "available_metrics": dataset.raw_metrics.keys().cloned().collect::<Vec<_>>(),
    });
    let text = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("Failed to serialize dataset JSON: {}", e))?;
    fs::write(&path, text)
        .map_err(|e| format!("Failed to write {}: {}", path.display(), e))?;
    Ok(path)
}
