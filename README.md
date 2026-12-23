# Multi-modal physiological monitoring

Reads a person's physiological state from an ordinary webcam — no contact sensors — and streams
it to a dashboard. It combines several signals so that no single one has to carry the estimate.

## What it measures

| Signal | Method |
|--------|--------|
| Heart rate + HRV (RMSSD, SDNN, pNN50) | CHROM remote photoplethysmography — pulse from tiny colour changes in the skin |
| SpO2 (estimate) | from the same rPPG signal |
| Respiration rate | movement of facial landmarks, Welch power spectrum |
| Drowsiness | PERCLOS, microsleep and blink detection |
| Emotion | DeepFace, falling back to FER, then a heuristic |
| Stress | statistical fusion of the above into a classification |

## Running it

```bash
pip install -r requirements.txt
python main.py
```

It opens the webcam, serves a dashboard, and persists readings to SQLite (WAL mode) with rotating
logs. A REST API exposes the data:

```
GET /api/metrics   /api/history   /api/stats   /api/export
GET /api/alerts    /api/alerts/summary          /api/health
```

See `STARTUP_GUIDE.md` and `DEVELOPER_GUIDE.md` for configuration and internals.

## Scope

This is a research and demonstration build. Camera-based vitals are estimates and are affected by
lighting, movement and skin tone; it is **not a medical device** and must not be used for
diagnosis or monitoring where a real measurement matters.
