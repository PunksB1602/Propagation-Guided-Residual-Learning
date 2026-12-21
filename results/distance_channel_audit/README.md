# Distance-channel audit

Output of `scripts/analysis/audit_distance_channel.py` over the 32,750 converted maps of Tasks 1–3: `distance_channel_audit.json` (summary) and `distance_channel_per_file.csv` (one row per map). The audit compares the stored `distance_img` channel with the distance recomputed from `tx_xy` and `resolution_m`; the models use the recomputed distance and not the stored channel ([docs/DATA_CONTRACT.md](../../docs/DATA_CONTRACT.md)).
