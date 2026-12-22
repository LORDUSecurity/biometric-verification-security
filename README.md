![Biometric verification under adversarial attack](assets/banner.png)

# Face verification under adversarial attack — ArcFace R50 and the robust variant C3

1:1 face verification with ArcFace R50 (WebFace600K, 512-d, InsightFace buffalo_l) aligned by SCRFD det_10g
and Umeyama on the LFW v2 protocol: 553 genuine probes, 54,747 impostor pairs, 100 test identities. The
threshold θ* = 0.2053 and the consistency bound τ = 0.1254 are calibrated on validation only; the
test set is evaluated once. The v1 InceptionResnetV1 VGGFace2 baseline (FRR 14.10 % at FAR 0.046 %) stays in
the comparison on the identical split. Defences: C1 multi-transformation consistency, C2 randomized smoothing
with a certified L2 radius, and C3 — the extractor adversarially fine-tuned on the 151 LFW training identities,
disjoint from validation and test.

| | |
| --- | --- |
| **1.45 %** | FRR on test at θ* (FAR 0.119%, 65 false accepts / 54,747 impostor pairs) — v1 baseline 14.10 % |
| **0.9927** | ROC AUC on test (EER 1.44%) |
| **99.5 % → 50.8 %** | adaptive EOT-PGD-20 ε = 8/255 success against C1: base ArcFace → C3 |
| **100/100** | test probes certified by C2 (σ = 0.03, N = 32, certified L2 radius 0.0635) |

## Results

![Genuine and impostor cosine scores on test, θ* = 0.205 and the EER threshold](figures/fig_b2_v3_scores.png)

| ROC on test | Attack success vs ε — PGD-20, EOT-adaptive and VGGFace2 transfer |
| --- | --- |
| ![ROC on test: ArcFace R50 AUC 0.9927](figures/fig_b2_v3_roc.png) | ![ASR vs epsilon: targeted PGD-20, C1 and adaptive EOT against base ArcFace](figures/fig_attack_v3_eps.png) |

| Adversarial probes at ε = 8/255 — original, perturbed, perturbation | C1 acceptance zone: consistency D(x) vs score s |
| --- | --- |
| ![Adversarial examples at eps 8/255](figures/fig_attack_v3_examples.png) | ![Scatter of D(x) vs s: clean probes, PGD-20, EOT-adaptive](figures/fig_attack_v3_c1_zone.png) |

| C3 training — loss and validation (clean FRR, adaptive ASR) | Robustness on test — base ArcFace vs C3 |
| --- | --- |
| ![C3 training curves](figures/fig_c3_training.png) | ![ASR by attack: base ArcFace vs C3](figures/fig_c3_robustness.png) |

| C2 randomized smoothing — σ = 0.03, N = 32 | Certified L2 radius — 100/100 probes certified |
| --- | --- |
| ![Smoothed cosine score distributions on test](figures/fig_defense_v3_rs.png) | ![Certified L2 radius, median 0.0635](figures/fig_certified_v3_radius.png) |

| Natural corruptions vs intentional attacks | D(x) detector: PGD-20 vs natural corruption |
| --- | --- |
| ![Natural corruptions vs adversarial perturbations, base and C3](figures/fig_natural_v3_vs_adv.png) | ![Detection of PGD-20 against natural corruption via D(x)](figures/fig_detector_v3_D.png) |

### Accuracy on test — clean, threshold calibrated on validation

| Extractor | FRR at θ* | FAR at θ* | EER | ROC AUC | C1 test FRR (τ) |
| --- | --- | --- | --- | --- | --- |
| InceptionResnetV1 VGGFace2 (v1 baseline, 160 px resize) | 14.10 % (78/553) | 0.046 % (25) | 1.78 % | 0.9981 | — |
| ArcFace R50 WebFace600K + SCRFD (base) | 1.45 % (8/553) | 0.119 % (65) | 1.44 % | 0.9927 | 2.35 % (0.1254) |
| ArcFace R50 robust C3 (adversarial fine-tuning) | 2.17 % (12/553) | 0.219 % (120) | 1.44 % | 0.9934 | 4.88 % (0.0713) |

Bootstrap 95 % CIs on test — base: FAR [0.090, 0.152] %,
FRR [0.54, 2.53] %; C3: FAR
[0.177, 0.265] %, FRR
[1.08, 3.44] %. C3 was selected at epoch 5 on validation only (selection: clean validation FRR + validation ASR C1 under EOT-PGD-20 ε = 8/255, same threat model as the test attacks).

### White-box, adaptive and transfer attacks on test — 200 targeted pairs

Perturbations are optimised in the delivered 250×250 image through the frozen SCRFD alignment (grid_sample);
C1 is evaluated on the resulting 112×112 crops. ASR = share of the targeted pairs accepted after the attack.

| Attack | Base ASR C0 | Base ASR C1 | C3 ASR C0 | C3 ASR C1 |
| --- | --- | --- | --- | --- |
| PGD-20, ε = 8/255 | 100.0 % | 0.5 % | 100.0 % | 0.5 % |
| PGD-20, ε = 16/255 | 100.0 % | 1.0 % | 100.0 % | 1.5 % |
| PGD-100, ε = 8/255 | 100.0 % | 0.5 % | 100.0 % | 0.0 % |
| EOT-PGD-20 adaptive to C1, ε = 8/255 | 100.0 % | 99.5 % | 99.0 % | 50.8 % |
| EOT-PGD-20 adaptive to C1, ε = 16/255 | 100.0 % | 100.0 % | 100.0 % | 88.9 % |
| Transfer from base ArcFace to C3, ε = 8/255 | — | — | 11.6 % | 3.0 % |
| Transfer from base ArcFace to C3, ε = 16/255 | — | — | 34.2 % | 4.5 % |
| Transfer from VGGFace2 to base ArcFace, ε = 8/255 | 7.5 % | 7.0 % | — | — |
| Query-budget attack (800 queries), ε = 8/255 | 20.0 % | 20.0 % | 10.0 % | 10.0 % |

On base ArcFace, FGSM ε = 8/255 reaches 99.5 % (C0) / 95.5 % (C1), PGD-20
ε = 4/255 100.0 % / 0.0 %, and VGGFace2 transfer 20.6 % /
20.1 % at ε = 16/255. Re-running SCRFD on the quantised adversarial images (50 pairs) moves the
landmarks by 1.49 px on average at ε = 8/255 (3.33 px at
ε = 16/255); frozen grid vs re-detected alignment: ASR C0 100 % /
100 % at ε = 8/255 and 100 % /
98 % at ε = 16/255.

### Randomized smoothing (C2, base ArcFace)

σ = 0.03, N = 32, θ_RS = 0.2034: test FAR 0.135 %, FRR 1.45 %.
Transfer PGD-20 ε = 8/255: ASR C2 100.0 %, C2+C1 0.5 %; adaptive
EOT ε = 8/255: 100.0 % / 1.0 %; ε = 16/255:
100.0 % / 8.0 %. Monte-Carlo certification (N0 = 100,
N1 = 400, α = 0.001): 100/100 probes certified,
certified L2 radius R = 0.0635 in [0,1]^(3×112×112) (0.0835
levels per pixel RMS).

### Natural corruptions and the D(x) detector

Eight natural corruptions applied in 250×250 through the frozen alignment on the 200 targeted test probes: clean
ASR stays ≤ 0.0 % (base) and ≤ 0.0 % (C3) for C0 (C1 ≤
0.0 % / 0.0 %). The consistency D(x) separates PGD-20 ε = 8/255 from
every natural corruption with AUC 1.0000 (base) / 0.9999 (C3), catching
100.0 % / 100.0 % of the attacks at 1 % false alarm; against the adaptive EOT
ε = 8/255 the AUC is 0.9582 / 0.9941.

### Licence and scope

Pretrained weights: InsightFace buffalo_l — `w600k_r50.onnx` (ArcFace R50, WebFace600K) and `det_10g.onnx`
(SCRFD), released for non-commercial research use. WebFace600K is a web-scraped dataset and may contain
identities also present in LFW; the protocol split is unchanged from v1. C3 starts from the same weights and
trains on the 151 training identities only. LFW still images only, no liveness detection — academic project,
ESI Rabat S5, 2026–2027.

## Demo app

Streamlit app on the ONNX models exported by step 9 of the product notebook. Model contract: `input` float32
[batch,3,112,112] RGB [0,1] → `embedding` float32 [batch,512], L2-normalised. The v1 vggface2 model (160 px
resize) stays selectable. Enrol 1–2 images, upload a probe, pick the extractor in the sidebar, read the scores
and the C0 / C1 / C2 verdicts (C2 is available for base ArcFace and vggface2).

![Demo app — same identity, ArcFace: s = 0.7717, D = 0.1117, s_RS = 0.7532, accepted by C0, C1 and C2](assets/app_demo_match.png)

![Demo app — impostor probe, ArcFace: s = 0.0045, rejected by C0, C1 and C2](assets/app_demo_impostor.png)

## Run it

```bash
# product notebook — executed on Kaggle (Tesla T4 x2, 12 steps)
#   notebooks/biometrie-pipeline-unique.ipynb   datasets: mohamedaminelord/biometrie-lfw311, arcface-buffalo-l, biometrie-v1-ref
# bonus — executed on CPU
#   notebooks/Bonus_S2_BioHashing.ipynb         BioHashing revocable 512-bit templates
# demo app — fetches the ONNX models (174 MB + 174 MB + 17 MB) via kagglehub
cd app && pip install -r requirements.txt && streamlit run app.py    # http://localhost:8501
```

The numbers and figures are outputs of the product notebook's GPU run (raw values in `pipeline/results/`, v1
JSONs in `pipeline/results_v1/`, run log `pipeline/biometrie-pipeline-v3.log`); the demo app runs the ONNX
models that run exports.

## Layout

```
assets/     banner + app demo screenshots
figures/    14 result figures produced by the GPU run (labels in French)
notebooks/  executed notebooks — biometrie-pipeline-unique (product, 12 steps) + BioHashing bonus
pipeline/   raw Kaggle run record — run log + results/ JSON (v1 in results_v1/)
app/        Streamlit demo — app.py, app_config.json, requirements.txt, README.md
```

LFW still images only, no liveness detection — academic project, ESI Rabat S5, 2026–2027.
