![Biometric verification under adversarial attack — LFW, FaceNet, PGD, C1 defense, C2 smoothing, ONNX](assets/banner.svg)

# Biometric verification under adversarial attack

A 1:1 face verification system built from FaceNet embeddings, broken with white-box PGD, and
hardened with two defenses that are measured rather than asserted: a multi-transformation
consistency check (C1) and randomized smoothing with a certified radius (C2). Nothing below is a
round number picked at a desk — every value is read from the executed runs committed in this
repo (`pipeline/results/*.json`, executed notebooks), fixed seeds, validation-only calibration,
test split touched once.

| | |
| --- | --- |
| **0.9981** | ROC AUC on test — 553 genuine probes, 54,747 impostor pairs, 100 identities |
| **0.046 %** | FAR at θ* = 0.6217 — 25 false accepts, threshold calibrated on validation only |
| **1.78 %** | EER on test — mean cosine 0.7414 genuine vs 0.0525 impostor |
| **100 % → 5.0 %** | PGD-20 success at ε = 8/255: undefended C0 vs consistency defense C1 |

The model is InceptionResnetV1 pretrained on VGGFace2 (27.9 M parameters, 512-d L2-normalised
embedding; nothing is retrained). A template is the L2-normalised mean of two enrolment
embeddings; a probe is accepted when cos(probe, template) ≥ θ*. θ* is the smallest threshold
whose validation FAR stays ≤ 0.1 % (60 identities, 325 probes, 19,175 impostor pairs). The test
split — 100 identities, 553 probes — belongs to the same v2 protocol (seed 42) as every table
below.

![Score distributions on test: genuine and impostor cosines, with the EER threshold and the calibrated threshold θ*](figures/fig_b2_scores.png)

## Baseline — C0

| | validation — calibration | test — evaluated once |
| --- | --- | --- |
| identities | 60 | 100 |
| genuine probes / comparisons | 325 | 553 |
| impostor pairs | 19,175 | 54,747 |
| FAR at θ* | 0.094 % | **0.046 %** (25 FA; 95 % CI 0.029–0.064 %) |
| FRR at θ* | 10.77 % | **14.10 %** (78 FR; 95 % CI 11.39–17.18 %) |
| EER | 1.85 % | **1.78 %** (95 % CI 1.08–2.54 %) |
| ROC AUC | 0.9987 | **0.9981** (95 % CI 0.9965–0.9991) |

Bootstrap intervals: 2,000 resamples for rates, 1,000 for curves. The same protocol run with the
casia-webface backbone (28.9 M parameters, θ* = 0.7731) reaches AUC 0.9213, EER 15.37 %,
FAR 0.108 %, FRR 83.00 % — it is kept as the substitute model for the transfer attack, not as a
contender.

| FAR / FRR against the threshold — θ* is the validation p99-driven operating point | ROC on test, both backbones |
| --- | --- |
| ![FAR and FRR curves on validation and test, θ* = 0.622](figures/fig_b2_farfrr.png) | ![ROC on test: vggface2 AUC 0.9981, casia-webface AUC 0.9213](figures/fig_b2_roc.png) |

Where the test errors concentrate: 50 of the 100 identities have at least one false rejection;
median per-identity FRR 8.33 %, worst 75 % (Valentino Rossi 3/4, Luis Horna 3/4). The lowest
genuine score is 0.279.

| genuine scores on test, sorted — the 78 false rejections are the left tail | per-identity FRR histogram |
| --- | --- |
| ![Sorted genuine scores, θ* = 0.622, 78 false rejections of 553](figures/fig_error_analysis.png) | ![FRR per identity: 50 of 100 identities without any false rejection](figures/fig_error_identities.png) |

## Attack — white-box PGD (targeted impersonation)

Threat: an impostor with a photo of himself (the probe), the victim's two enrolment photos and
white-box access to the model; the probe is perturbed inside an L∞ ball until it passes as the
victim. 200 attempts over 100 victims; before any attack, mean cosine 0.052 (max 0.608) and mean
D(x) 0.053.

| condition | ε (/255) | PSNR (dB) | ASR — C0 | ASR — C1 |
| --- | --- | --- | --- | --- |
| no attack | — | — | 0 % | 0 % |
| FGSM, 1 step | 8 | 30.37 | 0 % | 0 % |
| PGD-20 | 4 | 37.92 | 85.5 % | 0.5 % |
| PGD-20 | 8 | 33.03 | **100 %** | **5.0 %** |
| PGD-20 | 16 | 27.74 | 100 % | 39.0 % |
| PGD-100 | 8 | 32.87 | 100 % | 2.5 % |
| EOT-PGD-20, adaptive to C1 | 8 | 32.67 | 100 % | **100 %** |
| EOT-PGD-20, adaptive to C1 | 16 | 27.52 | 100 % | 100 % |
| transfer from casia-webface | 8 | 33.59 | 0.5 % | 0.5 % |
| transfer from casia-webface | 16 | 27.90 | 1.5 % | 1.5 % |
| black-box local search (SimBA-style), 800 queries | 8 | 32.91 | 10.0 % | 10.0 % |

The query-budgeted attack reaches 0 % at 100, 200 and 400 queries, 10.0 % at 800 (20 attempts).
The perturbation stays visually quiet: the 100 % PGD-20 row keeps PSNR at 33.03 dB — between
uniform L∞ noise 8/255 at 35.06 dB and Gaussian σ = 8/255 at 30.37 dB.

![ASR against the perturbation budget: PGD-20 targeted vs C1 and the adaptive EOT curve](figures/fig_attack_eps.png)

![Adversarial examples at ε = 8/255: original, perturbed probe and the amplified perturbation; the bottom row is the EOT-adaptive perturbation that stays inside D(x) ≤ τ](figures/fig_attack_examples.png)

## Defense C1 — multi-transformation consistency

D(x) = max(|s − s_T1|, |s − s_T2|), where T1 is the probe after a 5×5 median filter and T2 the
probe after a 2 px circular shift; accept only when s ≥ θ* **and** D(x) ≤ τ, with τ = 0.1615 =
p99 of D on the 325 genuine validation comparisons (mean 0.0514). Cost on test: FRR 14.10 % →
15.73 %, FAR unchanged at 0.046 %; mean D is 0.0563 on genuine and 0.0694 on impostor test
pairs. On a T4 the T1 views of 1,198 images take 36.6 s to embed, against 1.61 s for the
originals.

The table above shows the collapse — the same PGD-20 ε8 attack drops from 100 % to 5.0 % — and
its limit: an attacker who optimises through the transformation (expectation over
transformation) lands back inside the acceptance domain, ASR_C1 100 % with mean D 0.0477 ≤ τ.
Black-box queries and transfer barely move: 10 % at 800 queries, 1.5 % on transfer.

![Scatter of D(x) vs s: clean probes, PGD-20 ε8, EOT-adaptive](figures/fig_attack_c1_zone.png)

Natural corruptions barely move D: uniform noise L∞ 8/255, Gaussian noise σ 8/255 or 12/255,
JPEG quality 60 or 30, Gaussian blur σ 1.0, ×2 downsampling, brightness ×1.15 all stay at
ASR_C1 ≤ 0.5 %. Used alone, D(x) separates PGD-8 from every one of those natural corruptions
with AUC 0.9957–0.9981 (95–98 % detection at 1 % false alarm) — and fails on the adaptive EOT
attack (AUC 0.44–0.50).

| C1: natural corruptions vs intentional attacks | D(x) as a PGD vs natural-corruption detector |
| --- | --- |
| ![ASR without defense and with C1 across natural corruptions and two intentional attacks](figures/fig_natural_vs_adv.png) | ![AUC of the D(x) detector against each natural corruption, all near 1.0](figures/fig_detector_D.png) |

## Defense C2 — randomized smoothing, certified radius

C2 score: cos(mean of N = 32 embeddings of the probe under Gaussian noise σ = 0.03, template);
θ_RS = 0.6229 calibrated on validation by the same FAR ≤ 0.1 % rule. Test cost is essentially
none: FAR 0.0475 % (26 FA), FRR 13.92 % (77 FR). σ = 0.05 gives the same FAR and FRR 15.01 %.

C2 stops no score-level attacker: PGD transfer (ε8, ε16) and adaptive EOT (ε8, ε16) all reach
ASR_C2 100 %. What smoothing buys instead is a certified L2 radius: Monte-Carlo certification
(100-gallery, N0 = 100, N1 = 400, α = 0.001) certifies 100 / 100 test probes with R > 0, median
R = 0.0635 on the [0,1] input — about 0.06 RMS levels of 255 per pixel.

| C2 score distributions, σ = 0.03, N = 32 | certified radius, 100 / 100 probes |
| --- | --- |
| ![Smoothed cosine score distributions on test, genuine vs impostor, θ_RS = 0.623](figures/fig_defense_rs.png) | ![Certified L2 radius of the 100 certified probes, median 0.0635](figures/fig_certified_radius.png) |

## ONNX export and the demo app

| | |
| --- | --- |
| file | `model_face_embed.onnx` — 94.0 MB, opset 17, sha256 `2702b3bf…cff766` |
| input → output | `float32 [batch,3,160,160]`, RGB in [0,1] → `float32 [batch,512]`, L2 norm 1 |
| parity vs PyTorch | 20 images, max abs diff 1.08e-7, min cosine 0.99999988 |
| latency | 17.56 ms per embedding, batch 1, CPU, ONNX Runtime 1.32.0 |

The weights are not committed (94 MB); `app/` downloads them on first launch from the public
Kaggle dataset `mohamedaminelord/modele-onnx-securite-biometrique` via `kagglehub`, no
credential needed. The same `verify()` function the Streamlit page calls is exercised in the
executed notebook with the ONNX model on CPU:

| case | s | s_T1 | s_T2 | D(x) | C0 | C1 | s_RS (N = 16) | C2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| same identity | 0.8441 | 0.8225 | 0.8917 | 0.0476 | accept | accept | 0.8429 | accept |
| impostor | −0.2665 | — | — | 0.0503 | reject | reject | — | reject |

## Bonus — BioHashing template protection (S2)

A second block evaluates the template-database threat: a per-identity secret key projects the
512-d embedding on a random orthonormal basis and binarises the result. The stored template is a
512-bit code = 64 bytes, 32× smaller than the 2,048-byte float32 template; a probe is verified
under the claimed identity's key, Hamming similarity ≥ θ*_BH = 0.4376 (validation, FAR ≤ 0.1 %
rule).

| | |
| --- | --- |
| EER / FAR / FRR on test | 1.97 % / 0.042 % (23 FA) / 16.64 % (92 FR) — AUC 0.9977 |
| key-length sweep — EER on test | 64 bits 6.42 % · 128 bits 3.11 % · 256 bits 2.29 % · 512 bits 1.97 % |
| revocation (new key) | old↔new template similarity 0.0016 ± 0.0446; 0 / 553 revoked probes accepted by the old template; post-revocation EER 2.01 %, FAR 0.044 %, FRR 17.54 % |
| non-associability (two apps, independent keys) | linking AUC 0.4972; same identity 0.0004 ± 0.0452; max \|s\| 0.1680 |
| wrong key / wrong claimed identity | 0 / 553 accepted · 1 / 553 (0.181 %) |
| compromised key | cos(T̂, T_u) = 0.7990 ± 0.0089; 100 % of reconstructed templates above θ* — non-invertibility holds only while the key is secret |
| C1 + S2 end to end | FAR 0.020 %, FRR 19.71 %, 102.8 ms per verification (S2 adds 0.071 ms encode + 0.085 ms compare; the 512×512 QR key costs 324.0 ms once) |

Seeds are fixed (`SEED = 42`, `KEYS_BASE = 2026`) for reproducibility only — not a key-management
design; see [Scope and limits](#scope-and-limits).

## Run it

```bash
# notebooks — Kaggle, Colab or any local Jupyter, then Run All.
# LFW is fetched by scikit-learn (~200 MB); the bonus notebook pulls the ONNX model via kagglehub.
#   notebooks/Notebook_Securite_Biometrique.ipynb   C0, B2, PGD attack, C1, ONNX app test — ~14 min CPU
#   notebooks/Bonus_S2_BioHashing.ipynb             BioHashing template protection — ~2 min 30 CPU

# demo app
cd app
pip install -r requirements.txt    # streamlit, onnxruntime, numpy, pillow, kagglehub
streamlit run app.py               # http://localhost:8501
```

Python 3.10+. The full GPU pipeline (`pipeline/biometrie-pipeline-unique.ipynb`, 8 steps:
embeddings → protocol → baseline → PGD → C1 → smoothing + certification → robustness → ONNX) was
executed on a Kaggle Tesla T4 — Python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0+cu130 —
and its log and JSON outputs are kept under `pipeline/`. It is the record of the run quoted on
this page; the two notebooks above are the portable, self-contained re-execution on CPU.

## Scope and limits

- LFW still images only — 5,425 images, 311 identities available, 160 identities in the protocol
  (60 validation + 100 test), two enrolment images per identity. Absolute rates are not comparable
  to unrestricted-LFW benchmarks.
- No liveness / presentation-attack detection, no video, no capture pipeline.
- C1 is broken by an adaptive EOT-PGD attacker (100 % ASR at ε = 8/255); C2 does not resist
  score-level attacks (100 % ASR_C2) and contributes only a certified radius.
- BioHashing keys derive deterministically from a fixed seed; with the key, every template
  reconstructs above θ*.
- No real biometric data is collected or distributed; the identities are public LFW labels.
- Academic project — ESI Rabat, semester 5, « Projet intégrateur — Sécurité biométrique »,
  2026–2027. A pedagogical analysis, not a security certification. Positioned against loi 09-08
  (CNDP), GDPR art. 9 and 35, ISO/IEC 24745 and ISO/IEC 30107; none of them is audited or
  claimed.

## Layout

```
assets/banner.svg                       README banner
notebooks/
  Notebook_Securite_Biometrique.ipynb   executed, portable: C0, B2, PGD attack, C1, ONNX app test
  Bonus_S2_BioHashing.ipynb             executed, portable: BioHashing template protection
  README_bonus.txt                      bonus notes (FR)
pipeline/                               GPU run record (Kaggle, Tesla T4)
  biometrie-pipeline-unique.ipynb          the 8-step pipeline as executed
  biometrie-pipeline-unique.log            execution log
  results/*.json                           JSON outputs quoted on this page
figures/                                12 figures produced by that run (labels in French)
app/                                    Streamlit demo — app.py, app_config.json, requirements.txt, README.md (FR)
```
