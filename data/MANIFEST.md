# Empirical panel

[**Kenneth R. French Data Library, 49 Industry Portfolios, daily**](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip).
The exact input is the host-staged extract `/tmp/sota-data/ff49_daily_2000_2026.csv`.
October 2026 observation vintage, 2000-01-03 through 2026-10-30 inclusive.
The staging file has no vendor retrieval timestamp or weighting label.
The live archive may be revised. Use the pinned extract for replication.

6,748 observations plus a header, 50 columns (YYYYMMDD date and 49 simple
daily returns as decimal fractions in source order). 330,652 returns, all
finite, dates strictly increasing. No rows, columns or digits changed.
Compressed with Python 3.12 gzip.compress(raw, mtime=0).

| Bytes identified | SHA-256 |
|---|---|
| data/ff49.csv.gz | b49ece100f727e68ee07029f38b2f64ea13e00c22c0b0a2ea870cb7afeb3b7ca |
| decompressed staging CSV | b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951 |

The pre-existing test fixture [benchmarks/sveny.csv](../benchmarks/sveny.csv)
is from the [Federal Reserve nominal yield curve](https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv),
2020–2024 complete dates, 1,251 rows plus header, date and SVENY01–30 in
percentage points. SHA-256 fecee6c5533e43012275e14eae8434b1a145875f08226b166befefb9ae3c2c73.
