![Biometric verification under adversarial attack](assets/banner.png)

# Biometric verification under adversarial attack

1:1 face verification with FaceNet embeddings (InceptionResnetV1, VGGFace2, 512-d), broken with
white-box PGD and defended by a multi-transformation consistency check (C1) and randomized
smoothing with a certified radius (C2). Measured on the LFW v2 protocol — 553 genuine probes,
54,747 impostor pairs, 100 identities; θ* = 0.6217 calibrated on validation only, test evaluated
once.

| | |
| --- | --- |
| **0.9981** | ROC AUC on test |
| **0.046 %** | FAR at θ* (25 false accepts) |
| **1.78 %** | EER on test |
| **100 % → 5.0 %** | PGD-20 success at ε = 8/255: no defense → C1 |

## Results

![Genuine and impostor cosine scores on test, with θ* = 0.622 and the EER threshold](figures/fig_b2_scores.png)

| ROC on test — VGGFace2 vs the casia-webface substitute | PGD-20 success against the perturbation budget |
| --- | --- |
| ![ROC on test: vggface2 AUC 0.9981, casia-webface AUC 0.9213](figures/fig_b2_roc.png) | ![ASR vs epsilon: PGD-20 targeted, C1 and adaptive EOT](figures/fig_attack_eps.png) |

| Adversarial probes at ε = 8/255 — original, perturbed, perturbation | C1 acceptance zone: consistency D(x) vs score s |
| --- | --- |
| ![Adversarial examples at eps 8/255](figures/fig_attack_examples.png) | ![Scatter of D(x) vs s: clean probes, PGD-20, EOT-adaptive](figures/fig_attack_c1_zone.png) |

| C2 randomized smoothing — σ = 0.03, N = 32 | Certified L2 radius — 100 / 100 probes certified |
| --- | --- |
| ![Smoothed cosine score distributions on test](figures/fig_defense_rs.png) | ![Certified L2 radius, median 0.0635](figures/fig_certified_radius.png) |

## Demo app

Streamlit app on the ONNX model exported by step 8 of the product notebook (94 MB, opset 17, CPU):
enrol 2 images, upload a probe, read the scores and the C0 / C1 / C2 verdicts.

![Demo app — same identity: s = 0.8441, D = 0.0476, s_RS = 0.8429, accepted by C0, C1 and C2](assets/app_demo_match.png)

![Demo app — impostor probe: s = −0.2665, rejected by C0, C1 and C2](assets/app_demo_impostor.png)

## Run it

```bash
# product notebook — executed on Kaggle (Tesla T4, 15 min), 8 steps
#   notebooks/biometrie-pipeline-unique.ipynb   dataset mounted: mohamedaminelord/biometrie-lfw311
# bonus — executed on CPU
#   notebooks/Bonus_S2_BioHashing.ipynb         BioHashing revocable 512-bit templates
# demo app — fetches the ONNX model (94 MB) via kagglehub
cd app && pip install -r requirements.txt && streamlit run app.py    # http://localhost:8501
```

The Results numbers and figures are outputs of the product notebook's GPU run (raw values in
`pipeline/results/`); the demo app runs the ONNX model it exports.

## Layout

```
assets/     banner + app demo screenshots
figures/    12 result figures produced by the GPU run (labels in French)
notebooks/  executed notebooks — biometrie-pipeline-unique (product, 8 steps) + BioHashing bonus
pipeline/   raw Kaggle run record — run log + JSON results quoted above
app/        Streamlit demo — app.py, app_config.json, requirements.txt, README.md
```

LFW still images only, no liveness detection — academic project, ESI Rabat S5, 2026–2027.
