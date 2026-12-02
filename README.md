# CellGPT Atlas — cellgptmap.com

Static site for the CellGPT Atlas plus the open-data pipelines behind it.

> **Research use only.** Nothing here is a medical device or a clinical decision tool. Do not use outputs to choose treatment for any patient. The Atlas opens on a simulated reference map, which is labelled as such in the interface.

## Collaboration and support wanted
CellGPT Atlas is an early-stage, independent open project. I'm looking for:

- **Collaborators:** pathologists, cancer biologists, oncologists and ML engineers who want to test cross-organ tumour cell similarity on open data, add cancer types, or review the methods.
- **Institutions with open or shareable slide collections**, under their own ethics approvals, for external validation.
- **Funding, compute and cloud credits** (GPU time, research grants, fellowships) to scale the pipelines from hundreds to tens of thousands of slides.

**Where things stand.** The pipelines run end to end on public data (TCGA, CPTAC, BreakHis, PanNuke). They include pre-set conditions that a candidate "new pattern" must pass, and cross-organ known-answer tests. So far no new pattern has passed all three conditions, and 4 of 7 known-answer tests pass. These are the honest baselines that the next round of data and compute should improve.

**Get in touch:** open a GitHub issue using the *Collaboration* template, or email drmedahmed@gmail.com.

## Contributing
Issues and pull requests are welcome: new open datasets, encoders, tests, or cancer types. Use only openly licensed, de-identified data, and cite its source in the notebook. Never commit tokens. Put them in Colab Secrets.

## Layout
- `index.html`, `atlas.html` — the Atlas (single-file build). Opens with a clearly labelled simulated reference atlas; real data load from `data/`.
- `data/wdbc.csv` — Wisconsin Diagnostic Breast Cancer data (UCI, CC BY 4.0), used by the real-data loader.
- `data/live_results.csv` — optional. If present (header `id,x,y,z,cluster`), the Atlas loads it as "live open-slide results".
- `vercel.json` — Vercel config. `pipelines/` is excluded from deployment by `.vercelignore`.
- `pipelines/colab/` — Colab notebooks and `cellgpt_core.py`: stain normalisation, prototypes, gated ABMIL, retrieval, stacking, calibration/conformal, the three new-pattern conditions, and cross-organ known-answer tests.
- `pipelines/cellgemma/` — CellGPT × CellGemma bridge (google/cellgemma-e4b, Apache 2.0) for cross-tumour similarity in expression space. Every CellGemma result is checked against the mean-shift baseline (the average response, which is what Google's model card compares to) and against rerun noise; see `fingerprint_controls` and `compare_to_baseline`. `test_bridge_baseline.py` checks these on simulated data.

## Licence
Code is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution and for third-party data, which keep their own licences.

## Deploy
Import this repository into Vercel (framework preset: Other, no build command, output directory `.`).

## Data credits
TCGA/GDC, CPTAC, BreakHis, PanNuke, CELLxGENE Census, UCI WDBC — each under its own licence; see the notebooks for citations.

Creator & lead architect: Amr Ahmed, MBBS, MSc (ORCID 0000-0003-3477-236X), Amro Innovations.
