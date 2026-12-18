# PawSponsor — Long-Stay Spotlight: 3-minute judge walkthrough

## Try it (no setup)
1. Open `index.html` (GitHub Pages link in the Writeup).
2. Click a sample pet — start with **"Senior dog, few photos"**.
3. Press **Predict long-stay risk**. The score is computed by a LightGBM model
   running 100% in your browser via ONNX (check the network tab: no API calls).
4. Scroll down: a sponsor page is auto-generated with an itemised weekly
   care-cost breakdown — the funding mechanism.
5. Try the **kitten** sample: the risk drops, showing the model reacts to
   age / photo count / description length in the expected direction.

## What it is
- Model: LightGBM binary classifier, target = "still unadopted after
  100 days" (AdoptionSpeed == 4), trained on the 14,993-row starter data.
- Validation: fixed-seed stratified 5-fold CV, out-of-fold AUC / log-loss,
  compared against a naive constant baseline and an age-only heuristic.
  Numbers: `metrics.json` (same folder).
- Deployment: ONNX in the browser + static hosting → hosting and inference
  cost ≈ $0 per 1,000 users, which is the Budget Deployment story.

## Honest limitations
- Trained only on listing attributes (no image features yet).
- Predictions are probabilities of a historical outcome, not guarantees;
  the sponsor flow is a demo with no real payment processing.
