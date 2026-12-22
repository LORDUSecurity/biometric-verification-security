# -*- coding: utf-8 -*-
"""Application de demonstration - verification faciale 1:1 (C0, C1, C2).
Lancement : streamlit run app.py
Trois extracteurs (configures dans app_config.json) :
  - arcface        : ArcFace R50 (WebFace600K, buffalo_l), alignement SCRFD det_10g + Umeyama -> 112x112 (defaut)
  - arcface_robust : variante C3 (fine-tuning adversarial), meme alignement et meme contrat
  - vggface2       : FaceNet InceptionResnetV1 (vggface2, v1), redimensionnement direct 160x160
Contrat des modeles : entree [S,S] RGB [0,1] -> embedding 512-d (normalisation L2 appliquee dans embed()).
Les modeles sont pris a cote de app.py s'ils y sont, sinon telecharges via kagglehub :
mohamedaminelord/modeles-arcface-securite-biometrique (v3.1) et mohamedaminelord/modele-onnx-securite-biometrique (v1).
"""
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

logging.getLogger("kagglehub").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "app_config.json"
DATASET_V2 = "mohamedaminelord/modeles-arcface-securite-biometrique/versions/3"
DATASET_V1 = "mohamedaminelord/modele-onnx-securite-biometrique"
ARC_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                    [41.5493, 92.3655], [70.7299, 92.3655]], dtype=np.float64)


@st.cache_data
def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def _download(dataset_id: str) -> str:
    import kagglehub
    return str(kagglehub.dataset_download(dataset_id))


def resolve_model(filename: str, v1_dataset: bool = False) -> Path:
    local = ROOT / filename
    if local.exists():
        return local
    root = Path(_download(DATASET_V1 if v1_dataset else DATASET_V2))
    hits = sorted(root.rglob(filename))
    if not hits:
        raise FileNotFoundError(f"{filename} introuvable dans le dataset {DATASET_V1 if v1_dataset else DATASET_V2}")
    return hits[0]


@st.cache_resource
def load_session(filename: str, v1_dataset: bool = False):
    return ort.InferenceSession(str(resolve_model(filename, v1_dataset)), providers=["CPUExecutionProvider"])


# --- detection SCRFD det_10g + alignement Umeyama 5 points (numpy + opencv, sans insightface) ---
def _nms(dets, thresh):
    x1 = dets[:, 0]; y1 = dets[:, 1]; x2 = dets[:, 2]; y2 = dets[:, 3]
    scores = dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


def _distance2bbox(points, distance):
    return np.stack([points[:, 0] - distance[:, 0], points[:, 1] - distance[:, 1],
                     points[:, 0] + distance[:, 2], points[:, 1] + distance[:, 3]], axis=-1)


def _distance2kps(points, distance):
    preds = []
    for i in range(0, distance.shape[1], 2):
        preds.append(np.stack((points[:, i % 2] + distance[:, i], points[:, i % 2 + 1] + distance[:, i + 1]), axis=-1))
    return np.stack(preds, axis=1)


def _scrfd_detect(det_sess, img_rgb_u8, det_cfg):
    """SCRFD det_10g : lettreboite en haut a gauche, 3 strides (8/16/32), 2 ancres par cellule."""
    h, w = img_rgb_u8.shape[:2]
    isz = int(det_cfg.get("taille_entree", 640))
    det_thresh = float(det_cfg.get("det_thresh", 0.5))
    nms_thresh = float(det_cfg.get("nms_thresh", 0.4))
    strides = [int(s) for s in det_cfg.get("strides", [8, 16, 32])]
    num_anchors = int(det_cfg.get("ancres_par_cellule", 2))
    im_ratio = float(h) / w
    if im_ratio > 1.0:
        new_height = isz
        new_width = int(new_height / im_ratio)
    else:
        new_width = isz
        new_height = int(new_width * im_ratio)
    det_scale = float(new_height) / h
    resized = cv2.resize(img_rgb_u8, (new_width, new_height))
    det_img = np.zeros((isz, isz, 3), dtype=np.uint8)
    det_img[:new_height, :new_width, :] = resized
    blob = (det_img[:, :, ::-1].astype(np.float32) - 127.5) / 128.0
    blob = blob.transpose(2, 0, 1)[None].astype(np.float32)
    outs = det_sess.run(None, {det_sess.get_inputs()[0].name: blob})
    fmc = len(strides)
    scores_list, bboxes_list, kpss_list = [], [], []
    for idx, stride in enumerate(strides):
        scores = np.asarray(outs[idx]).reshape(-1)
        bbox_preds = np.asarray(outs[idx + fmc]) * stride
        kps_preds = np.asarray(outs[idx + fmc * 2]) * stride
        height, width = isz // stride, isz // stride
        centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32) * stride
        centers = centers.reshape((-1, 2))
        centers = np.stack([centers] * num_anchors, axis=1).reshape((-1, 2))
        pos = np.where(scores >= det_thresh)[0]
        if pos.size == 0:
            continue
        bboxes = _distance2bbox(centers, bbox_preds)
        kpss = _distance2kps(centers, kps_preds).reshape((-1, 5, 2))
        scores_list.append(scores[pos])
        bboxes_list.append(bboxes[pos])
        kpss_list.append(kpss[pos])
    if not scores_list:
        return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)
    scores = np.concatenate(scores_list)
    order = scores.argsort()[::-1]
    bboxes = np.concatenate(bboxes_list) / det_scale
    kpss = np.concatenate(kpss_list) / det_scale
    pre_det = np.hstack((bboxes, scores[:, None])).astype(np.float32)[order, :]
    keep = _nms(pre_det, nms_thresh)
    return pre_det[keep, :], kpss[order, :, :][keep, :, :]


def _estimate_norm(lmk, size=112):
    """Similarite (Umeyama) qui envoie les 5 points sur le gabarit ArcFace ; renvoie M (2x3) source -> gabarit."""
    src = np.asarray(lmk, dtype=np.float64)
    dst = ARC_DST * (size / 112.0)
    mu_s = src.mean(0)
    mu_d = dst.mean(0)
    A = (dst - mu_d).T @ (src - mu_s) / len(src)
    U, D, Vt = np.linalg.svd(A)
    S = np.eye(2)
    if np.linalg.det(U @ Vt) < 0:
        S[-1, -1] = -1.0
    R = U @ S @ Vt
    sd = src - mu_s
    scale = float(np.trace(np.diag(D) @ S) / sd.var(axis=0).sum())
    t = mu_d - scale * R @ mu_s
    return np.c_[scale * R, t]


def _fallback_matrix(h, w, size=112, frac=0.86):
    s = min(h, w) * frac
    x0 = (w - s) / 2.0
    y0 = (h - s) / 2.0
    sc = size / s
    return np.array([[sc, 0.0, (0.5 - x0) * sc - 0.5], [0.0, sc, (0.5 - y0) * sc - 0.5]], dtype=np.float64)


def detect_align(det_sess, img_rgb_u8, det_cfg, size=112):
    """Visage unique, ou parmi plusieurs celui dont la boite est la plus proche du centre de l'image
    -> 5 points -> Umeyama -> warpAffine size x size ; repli = recadrage centre 0.86."""
    det, kps = _scrfd_detect(det_sess, img_rgb_u8, det_cfg)
    if det.shape[0] > 0:
        h, w = img_rgb_u8.shape[:2]
        if det.shape[0] == 1:
            k = 0
        else:
            cx = (det[:, 0] + det[:, 2]) / 2.0
            cy = (det[:, 1] + det[:, 3]) / 2.0
            k = int(np.argmin(np.hypot(cx - w / 2.0, cy - h / 2.0)))
        M = _estimate_norm(kps[k], size)
        crop = cv2.warpAffine(img_rgb_u8, M, (size, size), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        meta = {"ok": True, "score": float(det[k, 4]), "nfaces": int(det.shape[0]), "repli": False}
    else:
        h, w = img_rgb_u8.shape[:2]
        M = _fallback_matrix(h, w, size)
        crop = cv2.warpAffine(img_rgb_u8, M, (size, size), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        meta = {"ok": False, "score": 0.0, "nfaces": 0, "repli": True}
    return crop, meta


def prepare(img: Image.Image, model_cfg, det_sess=None, det_cfg=None):
    """Image PIL -> (crop RGB uint8, meta). Size 112 : detection + alignement ; sinon redimensionnement direct."""
    size = int(model_cfg["taille_entree"])
    if size == 112 and det_sess is not None:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        crop, meta = detect_align(det_sess, arr, det_cfg, size)
    else:
        crop = np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8)
        meta = {"ok": True, "score": 1.0, "nfaces": 1, "repli": False}
    return crop, meta


def to_nchw(crop_u8: np.ndarray) -> np.ndarray:
    return (crop_u8.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


def normalize(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


def embed(sess, x: np.ndarray) -> np.ndarray:
    return normalize(sess.run(["embedding"], {"input": x.astype(np.float32)})[0][0])


def t_median(x: np.ndarray, k: int = 5) -> np.ndarray:
    pad = k // 2
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="reflect")
    win = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(2, 3))
    h, w = x.shape[2], x.shape[3]
    return np.median(win.reshape(x.shape[0], x.shape[1], h, w, k * k), axis=-1)


def t_shift(x: np.ndarray) -> np.ndarray:
    return np.roll(x, shift=(2, -2), axis=(2, 3))


def verify(sess, det_sess, det_cfg, mcfg, enroll_imgs, probe_img, run_c2=True, seed=0):
    crops_e, metas_e = [], []
    for im in enroll_imgs:
        c, m = prepare(im, mcfg, det_sess, det_cfg)
        crops_e.append(c)
        metas_e.append(m)
    T = normalize(np.mean([embed(sess, to_nchw(c)) for c in crops_e], axis=0))
    crop_p, meta_p = prepare(probe_img, mcfg, det_sess, det_cfg)
    xp = to_nchw(crop_p)
    e = embed(sess, xp)
    e1 = embed(sess, t_median(xp))
    e2 = embed(sess, t_shift(xp))
    s = float(normalize(e) @ T)
    s1 = float(normalize(e1) @ T)
    s2 = float(normalize(e2) @ T)
    D = max(abs(s - s1), abs(s - s2))
    c0 = s >= mcfg["theta_star"]
    c1 = c0 and (D <= mcfg["tau"])
    out = {"s": s, "s_t1": s1, "s_t2": s2, "D": D, "c0": c0, "c1": c1,
           "meta_probe": meta_p, "meta_enroll": metas_e}
    run_c2 = bool(run_c2) and mcfg.get("theta_rs") is not None and int(mcfg.get("n_rs_app") or 0) > 0
    if run_c2:
        rng = np.random.default_rng(seed)
        sigma, n = float(mcfg["sigma_rs"]), int(mcfg["n_rs_app"])
        acc = np.zeros(512, dtype=np.float64)
        for _ in range(n):
            noise = rng.normal(0.0, sigma, size=xp.shape).astype(np.float32)
            xn = np.clip(xp + noise, 0.0, 1.0)
            acc += embed(sess, xn)
        s_rs = float(normalize(acc / n) @ T)
        out["s_rs"] = s_rs
        out["c2"] = s_rs >= float(mcfg["theta_rs"])
    else:
        out["s_rs"] = None
        out["c2"] = None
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
    st.caption("Score cosinus avec gabarit enrole, seuils fixes sur validation ; defenses C1 (coherence) et C2 "
               "(lissage aleatoire). Trois extracteurs : ArcFace R50 (WebFace600K, alignement SCRFD), variante "
               "robuste C3 (fine-tuning adversarial) et FaceNet vggface2 (v1).")

    cfg = load_config()
    names = ["arcface", "arcface_robust", "vggface2"]
    names = [n for n in names if n in cfg["models"]] + [n for n in cfg["models"] if n not in names]
    default = cfg.get("modele_defaut", names[0])
    with st.sidebar:
        st.header("Modele")
        key = st.radio("Extracteur", names, index=names.index(default) if default in names else 0,
                       format_func=lambda k: cfg["models"][k]["label"])
        mcfg = cfg["models"][key]
        det_cfg = cfg.get("detector", {})
        use_v1 = (key == "vggface2")
        try:
            sess = load_session(mcfg["fichier"], use_v1)
            det_sess = load_session(det_cfg["fichier"]) if int(mcfg["taille_entree"]) == 112 else None
        except Exception as exc:
            st.error("Modele introuvable et telechargement impossible (" + type(exc).__name__ + ") : placez "
                     f"{mcfg['fichier']} a cote de app.py, ou verifiez Internet et kagglehub "
                     f"(pip install kagglehub) pour le recuperer depuis le dataset Kaggle public.")
            st.stop()
        st.header("Parametres calibres (validation)")
        st.write(f"theta* (seuil C0) : **{mcfg['theta_star']:.4f}**")
        st.write(f"tau (coherence C1) : **{mcfg['tau']:.4f}**")
        if mcfg.get("theta_rs") is not None:
            st.write(f"sigma / N (C2) : **{mcfg['sigma_rs']} / {mcfg['n_rs_app']}**")
            st.write(f"theta_RS (C2) : **{mcfg['theta_rs']:.4f}**")
        else:
            st.write("C2 : non calibre pour ce modele (C0 et C1 seulement).")
        if mcfg.get("alignement"):
            st.write("Pre-traitement : " + mcfg["alignement"])
        if mcfg.get("err_test"):
            et = mcfg["err_test"]
            st.caption(f"Test (seuil de validation) : FAR {100 * et['far']:.3f} %, FRR {100 * et['frr']:.2f} %, "
                       f"EER {100 * et['eer']:.2f} %, AUC {et['auc']:.4f}.")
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
        can_c2 = mcfg.get("theta_rs") is not None and int(mcfg.get("n_rs_app") or 0) > 0
        run_c2 = st.checkbox("Activer C2 (lissage aleatoire)", value=False, disabled=not can_c2)
        if can_c2:
            st.caption(f"C2 = moyenne de N={mcfg['n_rs_app']} embeddings d'images sonde bruitees "
                       f"(sigma={mcfg['sigma_rs']}), comparaison au meme gabarit.")
        else:
            st.caption("C2 indisponible pour ce modele.")

    if enr_files and probe_file:
        enr_imgs = [Image.open(f) for f in enr_files]
        probe_img = Image.open(probe_file)
        res = verify(sess, det_sess, det_cfg, mcfg, enr_imgs, probe_img, run_c2=run_c2)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Similarite s (C0)", f"{res['s']:.4f}")
        with c2:
            st.metric("Coherence D(x)", f"{res['D']:.4f}")
        if res["s_rs"] is not None:
            with c3:
                st.metric("Similarite lissee s_RS (C2)", f"{res['s_rs']:.4f}")

        mp = res["meta_probe"]
        if mp.get("repli"):
            st.warning("Aucun visage detecte sur la sonde : recadrage centre 0,86x utilise (repli).")
        elif int(mcfg["taille_entree"]) == 112:
            st.caption(f"Alignement sonde : {mp['nfaces']} visage(s) detecte(s), score {mp['score']:.3f}.")

        st.markdown("#### Decisions")
        badge(res["c0"], "C0 - baseline (s >= theta*)")
        badge(res["c1"], "C1 - baseline + coherence (s >= theta* et D <= tau)")
        if res["c2"] is not None:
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
