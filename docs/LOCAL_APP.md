# Local disaster damage assessment page

Run the single-page xBD-S12 assessment interface from the repository root:

```sh
.venv/bin/python -m src.application.server
```

Then open `http://127.0.0.1:8765`. Select a disaster event and choose **Analyse Disaster**. The server first reuses valid inference artifacts. For a patch without a saved result, it runs the existing six-checkpoint inference CLI only when all four local Sentinel TIFFs are available. It does not download data. New results are written to a unique folder under `outputs/disaster_assessment/`, leaving existing outputs untouched.

The page displays actual output rasters and PNGs, per-patch and combined predicted pixel counts, localization visuals, acquisition metadata, and links to the output files. Events without results or local inputs are reported with the missing-input reason. Pixel totals are predictions, not building counts or accuracy measurements.