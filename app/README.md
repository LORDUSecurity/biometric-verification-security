# Demo app — 1:1 face verification (C0, C1, C2)

Streamlit demo of the product notebook (`../notebooks/biometrie-pipeline-unique.ipynb`): enrol 1–2 images of an
identity, upload a probe, read the cosine score s, the consistency D(x) and, optionally, the randomized-smoothing
score s_RS, with the C0 / C1 / C2 verdicts. CPU only (ONNX Runtime).

## Extractors (`app_config.json`)

| Key | Model | File | Input | θ* (C0) | τ (C1) | θ_RS (C2) | Test FAR | Test FRR | EER | AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `arcface` | ArcFace R50 (WebFace600K, buffalo_l) | model_face_arcface.onnx | 112×112 | 0.2053 | 0.1325 | 0.2034 | 0.119 % | 0.18 % | 0.18 % | 0.9996 |
| `arcface_robust` | ArcFace R50 robuste (C3, fine-tuning adversarial) | model_face_arcface_robust.onnx | 112×112 | 0.4651 | 0.0540 | 0.4753 | 0.060 % | 3.44 % | 0.36 % | 0.9986 |
| `vggface2` | FaceNet InceptionResnetV1 (vggface2, v1) | model_face_embed.onnx | 160×160 | 0.6217 | 0.1615 | 0.6229 | 0.046 % | 14.10 % | 1.78 % | 0.9981 |

- `arcface` (default) and `arcface_robust` (C3) align the face with SCRFD `det_10g` + a 5-point Umeyama
  similarity to the ArcFace 112×112 template; when several faces are detected, the one whose box centre is
  closest to the image centre is kept; if no face is detected the app falls back to a centred 0.86× crop.
  `vggface2` is the v1 FaceNet model: direct resize to 160×160, no detection.
- Model contract: `input` float32 [batch,3,112,112] (or 160) RGB [0,1] → `embedding` float32 [batch,512];
  embeddings are L2-normalised by the app.
- Thresholds are calibrated on validation only (60 identities, 325 probes, 19,175 impostor pairs): θ* is the
  smallest validation threshold with FAR ≤ 0.1 %, τ the 99th percentile of D(x) on the 325 genuine validation
  pairs, θ_RS the validation threshold of the smoothed score (N = 32). C2 is calibrated for `arcface`,
  `arcface_robust` and `vggface2`.

## Install and run

```
cd app
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. Models are picked up from this folder when present; otherwise the app downloads them
on first launch via `kagglehub` from the public Kaggle datasets `mohamedaminelord/modeles-arcface-securite-biometrique`
(arcface, arcface_robust, det_10g) and `mohamedaminelord/modele-onnx-securite-biometrique` (vggface2). Internet
is needed on first launch; later launches use the kagglehub cache.

## Decisions

- `s` = cos(embedding(probe), T), T = L2-normalised mean of the enrolment embeddings. **C0**: accept if s ≥ θ*.
- T1 = median filter 5×5 on the probe crop, T2 = circular shift of 2 px;
  `D(x) = max(|s − s_T1|, |s − s_T2|)`. **C1**: accept if s ≥ θ* and D(x) ≤ τ.
- **C2** (optional, smooths the probe): mean of N embeddings of the probe with Gaussian noise σ (N = 16, σ = 0.03
  in the app; N = 32 for calibration), accept if s_RS ≥ θ_RS.

## Verified on the demo images (code of this app, CPU, ONNX Runtime)

Demo pair: enrolment `Abdullah_Gul_0001/0002`, probe `Abdullah_Gul_0003` (same identity) and `Aaron_Eckhart_0001`
(impostor). Scores agree with an independent ONNX Runtime reference to < 1e-6.

- `arcface` — same identity: s = 0.7717, D = 0.1117, s_RS = 0.7532 | C0 = True, C1 = True | C2 = True. Impostor: s = 0.0045, D = 0.0295 | C0 = False, C1 = False.
- `arcface_robust` — same identity: s = 0.7100, D = 0.0172, s_RS = 0.6920 | C0 = True, C1 = True | C2 = True. Impostor: s = 0.0414, D = 0.0247 | C0 = False, C1 = False.
- `vggface2` — same identity: s = 0.8441, D = 0.0476, s_RS = 0.8429 | C0 = True, C1 = True | C2 = True. Impostor: s = -0.2665, D = 0.0503 | C0 = False, C1 = False.

CPU latency, batch 1 (ONNX Runtime): ArcFace base 149.6 ms, C3 148.2 ms per
embedding, SCRFD detection 152.2 ms; a full C0+C1+C2 verification of the base model takes ~3.5 s.

## Files

- `app.py` — Streamlit interface and verification code.
- `app_config.json` — models, thresholds, detector settings (v3.1).
- `requirements.txt` — streamlit, onnxruntime, numpy, pillow, kagglehub, opencv-python-headless.
- `README.md` — this notice.
