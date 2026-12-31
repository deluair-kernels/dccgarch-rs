//! Rectangular time series. Missing levels break both adjacent differences.
use crate::DMatrix;
use flate2::read::MultiGzDecoder;
use std::{fs::File, io::Read, path::Path};

#[derive(Default, Clone, Copy)]
pub struct Options {
    /// Header and first column of date labels (CSV only).
    pub dated: bool,
    /// Take first differences. Implies dated for CSV.
    pub differences: bool,
    /// Drop incomplete rows. Otherwise fail on the first missing value.
    pub drop_missing: bool,
}

pub struct Panel {
    pub returns: DMatrix<f64>,
    pub missing_rows: usize,
}

fn number(s: &str) -> Result<Option<f64>, String> {
    let s = s.trim();
    if ["", "na", "n/a", "null", "nan", "."]
        .iter()
        .any(|v| s.eq_ignore_ascii_case(v))
    {
        return Ok(None);
    }
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .map(Some)
        .ok_or_else(|| format!("invalid number {s:?}"))
}

/// CSV or a JSON array of numeric rows (null denotes missing), optionally gzip.
pub fn load(path: impl AsRef<Path>, opts: Options) -> Result<Panel, String> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|e| e.to_string())?;
    let compressed = path.extension().is_some_and(|s| s == "gz");
    let input: Box<dyn Read> = if compressed {
        Box::new(MultiGzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let base = if compressed {
        path.with_extension("")
    } else {
        path.to_owned()
    };
    let mut width = None;
    let mut prev: Option<Vec<f64>> = None;
    let mut values = Vec::new();
    let mut missing_rows = 0;
    let mut append = |i: usize, row: Vec<Option<f64>>| -> Result<(), String> {
        if row.len() < 2 || row.len() != *width.get_or_insert(row.len()) {
            return Err(format!("invalid width on row {i}"));
        }
        let Some(row) = row.into_iter().collect::<Option<Vec<_>>>() else {
            if !opts.drop_missing {
                return Err(format!("missing data on row {i}"));
            }
            prev = None;
            missing_rows += 1;
            return Ok(());
        };
        if opts.differences {
            if let Some(last) = prev.replace(row) {
                for (v, u) in prev.as_ref().unwrap().iter().zip(last) {
                    let d = v - u;
                    if !d.is_finite() {
                        return Err(format!("difference overflow on row {i}"));
                    }
                    values.push(d)
                }
            }
        } else {
            values.extend(row)
        }
        Ok(())
    };
    if base.extension().is_some_and(|s| s == "json") {
        if opts.dated {
            return Err("JSON expects numeric rows without date labels".into());
        }
        let rows: Vec<Vec<Option<f64>>> =
            serde_json::from_reader(std::io::BufReader::new(input)).map_err(|e| e.to_string())?;
        for (i, row) in rows.into_iter().enumerate() {
            append(i + 1, row)?
        }
    } else {
        let dated = opts.dated || opts.differences;
        let mut csv = csv::ReaderBuilder::new()
            .has_headers(dated)
            .from_reader(input);
        for (i, row) in csv.records().enumerate() {
            let row = row.map_err(|e| e.to_string())?;
            let line = i + 1 + dated as usize;
            let numbers = row
                .iter()
                .skip(dated as usize)
                .map(number)
                .collect::<Result<_, _>>()
                .map_err(|e| format!("row {line}: {e}"))?;
            append(line, numbers)?
        }
    }
    if values.is_empty() {
        return Err("empty panel".into());
    }
    let n = width.unwrap();
    Ok(Panel {
        returns: DMatrix::from_row_slice(values.len() / n, n, &values),
        missing_rows,
    })
}
