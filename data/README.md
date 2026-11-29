# data/

Market data lives here but is **never committed** to Git (see `.gitignore`):

- `raw/`: files exactly as downloaded from NSE / Nifty Indices;
- `processed/`: cleaned series used by the experiments.

To rebuild them, run the download scripts in `scripts/` (added in Phase 1). NSE's terms limit
redistributing its data, so we share the scripts, not the files.
