# Data
Raw data is never committed. `make data` downloads it and writes `data/CHECKSUMS.sha256` - commit that file.

| Dataset | Source | Notes |
|---|---|---|
| SMD (28 machines, 38 channels) | NetManAIOps/OmniAnomaly, `ServerMachineDataset` | MIT-licensed repo. Train/test/test_label per machine. |
| PSM (25 features) | eBay/RANSynCoders, `data` | Data CC BY 4.0 (verify on the repo). |

Excluded: SMAP/MSL (test-set min/max scaling leaks). Optional later: SWaT (requires an access request).

**Unverified until first download:** the raw URLs in `scripts/download_data.py`, NaN counts, constant channels, PSM sampling interval
(needed to turn "false alarms per 1k points" into "per hour"). Run `python scripts/inspect_data.py` and record the answers here.
