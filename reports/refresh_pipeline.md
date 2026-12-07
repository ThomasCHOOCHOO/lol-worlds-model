# Refresh pipeline

Replaced on 2026-12-07 by `src/pipeline.py` (one command: pull, build,
gate, export, app copy). See README "Updating the model". The old
`src/refresh.py` retrained on every refresh and wrote into `model/` as it
went; it was removed.
