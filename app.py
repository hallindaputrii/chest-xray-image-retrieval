# -*- coding: utf-8 -*-
"""Demo Streamlit: Temu Kembali Citra Rontgen Dada (ResNet50 fine-tuned, PCA-128, cosine, voting top-10)."""
import os
import numpy as np
import cv2
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "assets")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

st.set_page_config(page_title="Temu Kembali Citra Rontgen Dada", page_icon="🩻", layout="wide")


@st.cache_resource(show_spinner="Memuat model dan database...")
def load_all():
    torch.set_num_threads(2)
    m = models.resnet50(weights=None)
    m.fc = nn.Identity()
    sd = torch.load(os.path.join(A, "resnet50_backbone_fp16.pt"), map_location="cpu")
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    m.load_state_dict(sd)
    m.eval()
    db = np.load(os.path.join(A, "db_emb.npy")).astype(np.float32)
    labels = np.load(os.path.join(A, "db_meta.npz"))["labels"]
    th = np.load(os.path.join(A, "thumbs.npz"))
    pca = np.load(os.path.join(A, "pca.npz"))
    return m, db, labels, th["data"], th["offsets"], pca["mean"], pca["components"]


def thumb(data, offsets, i):
    return cv2.imdecode(data[offsets[i]:offsets[i + 1]], cv2.IMREAD_GRAYSCALE)


@torch.no_grad()
def embed(model, img: Image.Image, mean, comps):
    g = np.array(img.convert("L"))
    g = cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA)
    x = np.repeat(g[None].astype(np.float32) / 255.0, 3, axis=0)
    x = torch.from_numpy(((x - MEAN) / STD)[None])
    f = model(x).numpy()[0]                      # embedding 2.048-d (belum dinormalisasi)
    z = (f - mean) @ comps.T                      # PCA 128-d
    return (z / (np.linalg.norm(z) + 1e-12)).astype(np.float32)


def search(model, db, labels, img, mean, comps, k):
    q = embed(model, img, mean, comps)
    sim = db @ q
    order = np.argsort(-sim)
    vote = {}
    for r, j in enumerate(order[:10], start=1):  # voting top-10, bobot 1/peringkat
        vote[labels[j]] = vote.get(labels[j], 0.0) + 1.0 / r
    pred = max(vote, key=vote.get)
    return order[:k], sim, pred, vote


tab1, tab2 = st.tabs(["Demo pencarian", "Tentang penelitian"])

with tab1:
    st.title("Temu Kembali Citra Rontgen Dada")
    st.caption("Unggah citra rontgen dada; sistem menampilkan citra database yang paling mirip beserta kelas dan skor kemiripan cosine. "
               "Alat bantu penelitian, **bukan alat diagnosis**.")
    model, db, labels, tdata, toff, pmean, pcomp = load_all()
    st.sidebar.header("Pengaturan")
    k = st.sidebar.slider("Jumlah hasil ditampilkan", 3, 12, 6)
    st.sidebar.caption(f"Database demo: {len(db):,} citra (subset dari database penelitian 20.765 citra).".replace(",", "."))

    samples = sorted(os.listdir(os.path.join(A, "samples"))) if os.path.isdir(os.path.join(A, "samples")) else []
    up = st.file_uploader("Unggah citra (PNG/JPG)", type=["png", "jpg", "jpeg"])
    pick = st.selectbox("...atau pilih contoh citra query", ["(tidak ada)"] + samples)

    img = None
    if up is not None:
        img = Image.open(up)
    elif pick != "(tidak ada)":
        img = Image.open(os.path.join(A, "samples", pick))

    if img is not None:
        idx, sim, pred, vote = search(model, db, labels, img, pmean, pcomp, k)
        c1, c2 = st.columns([1, 3])
        with c1:
            st.subheader("Query")
            st.image(img.convert("L"), use_container_width=True)
            st.success(f"Prediksi kelas (voting top-10): **{pred}**")
            tot = sum(vote.values())
            for c, v in sorted(vote.items(), key=lambda t: -t[1]):
                st.progress(min(1.0, v / tot), text=f"{c}: {v / tot:.0%}")
        with c2:
            st.subheader("Citra paling mirip")
            cols = st.columns(3)
            for n, j in enumerate(idx):
                with cols[n % 3]:
                    st.image(thumb(tdata, toff, j), caption=f"{n + 1}. {labels[j]} (cosine {sim[j]:.3f})", use_container_width=True)
        st.warning("Relevansi hanya berdasarkan kelas dataset. Kemiripan mungkin dipengaruhi ciri sumber citra (shortcut), "
                   "dan sistem belum divalidasi secara klinis.")
    else:
        st.info("Unggah citra atau pilih contoh di atas untuk memulai.")

with tab2:
    st.header("Ringkasan penelitian")
    st.markdown(
        "Temu kembali citra rontgen dada pada **COVID-19 Radiography Database lengkap (21.165 citra)** dengan 400 query seimbang kelas "
        "dan database 20.765 citra. Empat skenario: prapemrosesan, deskriptor klasik dan ukuran kemiripan, fusi fitur/PCA/pengindeksan, "
        "serta embedding CNN dan fine-tuning ResNet50.")
    st.table({
        "Sistem": ["HOG (Euclidean)", "Fusi klasik (HOG + SIFT-BoVW)", "ResNet50 ImageNet (cosine)", "ResNet50 fine-tuned (cosine)"],
        "mAP": [0.396, 0.446, 0.465, 0.963],
        "P@10": [0.694, 0.638, 0.776, 0.975],
        "Akurasi voting": [0.785, 0.720, 0.850, 0.980],
    })
    st.markdown("- Fine-tuning terawasi, bukan rekayasa fitur atau fusi, yang menggerakkan kualitas temu kembali.\n"
                "- Demo memakai PCA 128-d (mAP 0,967 pada penelitian) dan subset database agar ringan.\n"
                "- Keterbatasan: relevansi berbasis label, risiko shortcut sumber citra, satu pembagian data (seed 42).")
