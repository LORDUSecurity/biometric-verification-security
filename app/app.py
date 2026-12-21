# -*- coding: utf-8 -*-
"""Application de demonstration - verification faciale 1:1 (C0, C1, C2).
Lancement : streamlit run app.py
Modele : model_face_embed.onnx (entree [1,3,160,160] RGB [0,1] -> embedding 512-d L2).
S'il n'est pas present a cote de app.py, le modele (94 Mo) est telecharge depuis le dataset
Kaggle public mohamedaminelord/modele-onnx-securite-biometrique via kagglehub.
"""
import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model_face_embed.onnx"
CONFIG_PATH = ROOT / "app_config.json"
DATASET = "mohamedaminelord/modele-onnx-securite-biometrique"
IMG = 160
MEAN, STD = 0.5, 0.5


def resolve_model() -> Path:
    if MODEL_PATH.exists():
        return MODEL_PATH
    import kagglehub
    return Path(kagglehub.dataset_download(DATASET)) / "model_face_embed.onnx"


@st.cache_resource
def load_session():
    return ort.InferenceSession(str(resolve_model()), providers=["CPUExecutionProvider"])


@st.cache_data
def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((IMG, IMG), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    return x.transpose(2, 0, 1)[None]  # (1,3,160,160)


def embed(sess, x: np.ndarray) -> np.ndarray:
    return sess.run(["embedding"], {"input": x.astype(np.float32)})[0][0]


def t_median(x: np.ndarray, k: int = 5) -> np.ndarray:
    # x: (1,3,H,W) -> filtre median k x k par canal, padding reflect
    pad = k // 2
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="reflect")
    win = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(2, 3))  # (1,3,H,W,k,k)
    return np.median(win.reshape(x.shape[0], x.shape[1], IMG, IMG, k * k), axis=-1)


def t_shift(x: np.ndarray) -> np.ndarray:
    return np.roll(x, shift=(2, -2), axis=(2, 3))


def normalize(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


def verify(sess, cfg, enroll_imgs, probe_img, run_c2=True, seed=0):
    config = cfg
    x_enr = [preprocess(im) for im in enroll_imgs]
    T = normalize(np.mean([embed(sess, xe) for xe in x_enr], axis=0))
    xp = preprocess(probe_img)
    e = embed(sess, xp)
    e1 = embed(sess, t_median(xp))
    e2 = embed(sess, t_shift(xp))
    s = float(normalize(e) @ T)
    s1 = float(normalize(e1) @ T)
    s2 = float(normalize(e2) @ T)
    D = max(abs(s - s1), abs(s - s2))
    c0 = s >= config["theta_star"]
    c1 = c0 and (D <= config["tau"])
    out = {"s": s, "s_t1": s1, "s_t2": s2, "D": D, "c0": c0, "c1": c1}
    if run_c2:
        rng = np.random.default_rng(seed)
        sigma, n = config["sigma_rs"], config["n_rs_app"]
        acc = np.zeros(512, dtype=np.float64)
        for _ in range(n):
            noise = rng.normal(0.0, sigma, size=xp.shape).astype(np.float32)
            xn = np.clip(xp + noise, 0.0, 1.0)
            acc += embed(sess, xn)
        s_rs = float(normalize(acc / n) @ T)
        out["s_rs"] = s_rs
        out["c2"] = s_rs >= config["theta_rs"]
    return out


def badge(ok, label):
    color = "#1e8449" if ok else "#c0392b"
    txt = "ACCEPTE" if ok else "REJETE"
    st.markdown(
        f"<div style='border:1px solid {color};border-radius:6px;padding:8px 12px;margin:4px 0;'>"
        f"<b>{label}</b> : <span style='color:{color};font-weight:700;'>{txt}</span></div>",
        unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="Verification faciale - demonstration", layout="wide")
    st.title("Verification faciale 1:1 - demonstration")
    st.caption("FaceNet InceptionResnetV1 (vggface2, export ONNX) - score cosinus avec gabarit enrole - "
               "seuil fixe sur validation - defenses C1 (coherence) et C2 (lissage aleatoire).")

    try:
        sess = load_session()
    except Exception as exc:
        st.error("Modele ONNX introuvable et telechargement impossible (" + type(exc).__name__ + ") : "
                 "placez model_face_embed.onnx a cote de app.py, ou verifiez Internet et kagglehub "
                 "(pip install kagglehub) pour le recuperer depuis le dataset Kaggle public.")
        st.stop()
    cfg = load_config()

    with st.sidebar:
        st.header("Parametres calibres (validation)")
        st.write(f"theta* (seuil C0) : **{cfg['theta_star']:.4f}**")
        st.write(f"tau (coherence C1) : **{cfg['tau']:.4f}**")
        st.write(f"sigma / N (C2) : **{cfg['sigma_rs']} / {cfg['n_rs_app']}**")
        st.write(f"theta_RS (C2) : **{cfg['theta_rs']:.4f}**")
        with st.expander("Protocole"):
            st.write("Validation : 60 identites LFW, 325 sondes genuines, 19 175 paires imposteurs. "
                     "Test : 100 identites, 553 sondes, 54 747 paires imposteurs. "
                     "Le seuil theta* est le plus petit seuil de validation tel que FAR_val <= 0,1 %. "
                     "Aucun reglage n'est fait sur le test.")

    left, mid, right = st.columns([1.2, 1.2, 1.2])
    with left:
        st.subheader("Enrolement (1-2 images)")
        enr_files = st.file_uploader("Images d'enrolement", type=["jpg", "jpeg", "png"],
                                     accept_multiple_files=True, key="enr")
    with mid:
        st.subheader("Sonde a verifier")
        probe_file = st.file_uploader("Image sonde", type=["jpg", "jpeg", "png"], key="probe")
    with right:
        st.subheader("Options")
        run_c2 = st.checkbox("Activer C2 (lissage aleatoire)", value=False)
        st.caption(f"C2 = moyenne de N={cfg['n_rs_app']} embeddings d'images sonde bruitees (sigma={cfg['sigma_rs']}), "
                   "comparaison au meme gabarit.")

    if enr_files and probe_file:
        enr_imgs = [Image.open(f) for f in enr_files]
        probe_img = Image.open(probe_file)
        res = verify(sess, cfg, enr_imgs, probe_img, run_c2=run_c2)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Similarite s (C0)", f"{res['s']:.4f}")
        with c2:
            st.metric("Coherence D(x)", f"{res['D']:.4f}")
        if run_c2:
            with c3:
                st.metric("Similarite lissee s_RS (C2)", f"{res['s_rs']:.4f}")

        st.markdown("#### Decisions")
        badge(res["c0"], "C0 - baseline (s >= theta*)")
        badge(res["c1"], "C1 - baseline + coherence (s >= theta* et D <= tau)")
        if run_c2:
            badge(res["c2"], "C2 - lissage aleatoire (s_RS >= theta_RS)")

        st.markdown("#### Detail des scores")
        st.write(f"s = {res['s']:.4f} | s_T1 (median 5x5) = {res['s_t1']:.4f} | "
                 f"s_T2 (decalage 2 px) = {res['s_t2']:.4f} | D = {res['D']:.4f}")
        st.progress(float(np.clip((res["s"] + 1) / 2, 0, 1)))

        st.markdown("#### Images")
        cols = st.columns(len(enr_imgs) + 1)
        labels = [f"Enrolement {k + 1}" for k in range(len(enr_imgs))] + ["Sonde"]
        for k, im in enumerate(enr_imgs + [probe_img]):
            cols[k].image(im, caption=labels[k], use_container_width=True)
    else:
        st.info("Chargez 1-2 images d'enrolement et une image sonde pour lancer une verification.")


if __name__ == "__main__":
    main()
