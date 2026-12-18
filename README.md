# PawSponsor — Long-Stay Spotlight

Live demo for the **PetFinder.my – AI Fur Good** Kaggle hackathon.

A LightGBM model predicts a shelter listing's **long-stay risk** (still not
adopted after 100 days) and auto-generates a sponsor page with an itemised
weekly care-cost breakdown, so micro-sponsorship reaches the animals that
need it most.

- **Model runs 100% in the browser** (`model.onnx`, ~322 KB, onnxruntime-web).
  No server, no API calls → hosting + inference cost ≈ $0 per 1,000 users.
- Validation: fixed-seed stratified 5-fold CV, out-of-fold AUC 0.7782 /
  log-loss 0.4884 (naive constant baseline log-loss 0.5929). See `metrics.json`.
- Training / evaluation pipeline (public Kaggle notebook, end-to-end):
  https://www.kaggle.com/code/kobayashikamone/pawsponsor-long-stay-risk-lightgbm-to-onnx
- Judges: start with `JUDGES.md` (3-minute walkthrough).

Files: `index.html` (demo), `app.js` (in-browser inference + sponsor page
generation), `model.onnx`, `cat_mapping.json` (categorical code mapping shared
with the training pipeline), `metrics.json` (measured CV results).
