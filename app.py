"""
Streamlit App — 3D Point Cloud Feasibility Classifier
Loads pre-trained models from models/ directory. No Dataset-2 needed at runtime.
Run `python train_and_save.py` once to generate the models.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os, pickle

from scipy.spatial import ConvexHull
from scipy.stats import skew, kurtosis, zscore
from sklearn.neighbors import NearestNeighbors

# ============================================================
# Page config
# ============================================================
st.set_page_config(page_title="3D Point Cloud Classifier", layout="wide")
st.title("3D Point Cloud Feasibility Classifier")
st.markdown("Upload a `.ply` point cloud file and select a pipeline to classify it as **feasible** or **infeasible**.")

# ============================================================
# Feature extraction (identical to Q1-Q3)
# ============================================================

def parse_ply_bytes(raw_bytes):
    """Parse uploaded PLY file bytes into (N,3) numpy array."""
    text = raw_bytes.decode("utf-8", errors="ignore")
    lines = text.strip().split("\n")
    points = []
    in_data = False
    for line in lines:
        if in_data:
            parts = line.strip().split()
            if len(parts) >= 3:
                try:
                    points.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except ValueError:
                    continue
        elif line.strip() == "end_header":
            in_data = True
    return np.array(points) if points else np.zeros((0, 3))


def clean_points(points):
    if len(points) < 10:
        return points
    pts = np.unique(points, axis=0)
    z = np.abs(zscore(pts, axis=0))
    return pts[(z < 3).all(axis=1)]


def extract_baseline_features(pts):
    n = len(pts)
    mean = pts.mean(0); std = pts.std(0)
    mins = pts.min(0); maxs = pts.max(0); ranges = maxs - mins
    sk = skew(pts, axis=0); ku = kurtosis(pts, axis=0)
    eigvals = np.sort(np.linalg.eigvalsh(np.cov(pts.T)))[::-1]
    try:
        sub = pts[np.random.choice(n, min(10000, n), replace=False)]
        hull = ConvexHull(sub); hv, ha = hull.volume, hull.area
    except Exception:
        hv, ha = 0.0, 0.0
    return {
        'n_points': n,
        'mean_x': mean[0], 'mean_y': mean[1], 'mean_z': mean[2],
        'std_x': std[0], 'std_y': std[1], 'std_z': std[2],
        'min_x': mins[0], 'min_y': mins[1], 'min_z': mins[2],
        'max_x': maxs[0], 'max_y': maxs[1], 'max_z': maxs[2],
        'range_x': ranges[0], 'range_y': ranges[1], 'range_z': ranges[2],
        'skew_x': sk[0], 'skew_y': sk[1], 'skew_z': sk[2],
        'kurt_x': ku[0], 'kurt_y': ku[1], 'kurt_z': ku[2],
        'eig1': eigvals[0], 'eig2': eigvals[1], 'eig3': eigvals[2],
        'hull_volume': hv, 'hull_area': ha,
    }


def extract_local_eigen(pts, n_sample=2000, k=30):
    idx = np.random.choice(len(pts), min(n_sample, len(pts)), replace=False)
    sub = pts[idx]
    nn = NearestNeighbors(n_neighbors=k); nn.fit(sub); _, indices = nn.kneighbors(sub)
    desc = {n: [] for n in ['linearity','planarity','sphericity','omnivariance','anisotropy','surface_variation']}
    for i in range(len(sub)):
        ev = np.sort(np.linalg.eigvalsh(np.cov(sub[indices[i]].T)))[::-1]
        e1 = max(ev[0], 1e-10); e2 = ev[1]; e3 = ev[2]; es = e1+e2+e3
        desc['linearity'].append((e1-e2)/e1); desc['planarity'].append((e2-e3)/e1)
        desc['sphericity'].append(e3/e1); desc['omnivariance'].append((e1*e2*e3)**(1/3))
        desc['anisotropy'].append((e1-e3)/e1); desc['surface_variation'].append(e3/es)
    feats = {}
    for name, vals in desc.items():
        a = np.array(vals); feats[f'local_{name}_mean'] = np.mean(a); feats[f'local_{name}_std'] = np.std(a)
    return feats


def extract_density(pts, n_sample=3000, k=10):
    idx = np.random.choice(len(pts), min(n_sample, len(pts)), replace=False); sub = pts[idx]
    nn = NearestNeighbors(n_neighbors=k+1); nn.fit(sub)
    dists = nn.kneighbors(sub)[0][:, 1:]
    md = dists.mean(axis=1); ld = 1.0 / (md + 1e-10)
    return {'knn_dist_mean': np.mean(md), 'knn_dist_std': np.std(md),
            'knn_dist_max': np.max(md), 'density_mean': np.mean(ld), 'density_std': np.std(ld)}


def extract_spatial_bins(pts, n_bins=3):
    mins = pts.min(0); maxs = pts.max(0); r = maxs - mins; r[r == 0] = 1e-10
    bi = np.clip(((pts - mins) / r * n_bins).astype(int), 0, n_bins-1)
    bc = np.zeros(n_bins**3)
    for i in range(len(pts)):
        bc[bi[i,0]*n_bins**2 + bi[i,1]*n_bins + bi[i,2]] += 1
    bf = bc / len(pts)
    feats = {f'bin_frac_{i}': bf[i] for i in range(len(bf))}
    feats['bin_frac_std'] = np.std(bf)
    return feats


def extract_shape_ratios(pts, base):
    e1, e2, e3 = base['eig1'], base['eig2'], base['eig3']
    hv, ha = base['hull_volume'], base['hull_area']
    rx, ry, rz = base['range_x'], base['range_y'], base['range_z']
    return {
        'compactness': (hv**(2/3))/(ha+1e-10) if hv > 0 else 0,
        'elongation': e2/(e1+1e-10), 'flatness': e3/(e2+1e-10),
        'bbox_aspect_xy': rx/(ry+1e-10), 'bbox_aspect_xz': rx/(rz+1e-10),
        'bbox_aspect_yz': ry/(rz+1e-10),
    }


def extract_all_features(pts):
    base = extract_baseline_features(pts)
    f = {}; f.update(base)
    f.update(extract_local_eigen(pts))
    f.update(extract_density(pts))
    f.update(extract_spatial_bins(pts))
    f.update(extract_shape_ratios(pts, base))
    return f


# ============================================================
# Load pre-trained models
# ============================================================

MODELS_DIR = "models"

@st.cache_resource
def load_models():
    """Load all pre-trained pipeline models from models/ directory."""
    if not os.path.exists(MODELS_DIR):
        return None, None, None

    with open(os.path.join(MODELS_DIR, "feature_cols.pkl"), "rb") as f:
        feature_cols = pickle.load(f)

    with open(os.path.join(MODELS_DIR, "pipeline_names.pkl"), "rb") as f:
        pipeline_names = pickle.load(f)

    pipelines = {}
    for name in pipeline_names:
        safe_name = name.replace(":", "").replace("/", "").replace(" ", "_")
        filepath = os.path.join(MODELS_DIR, f"{safe_name}.pkl")
        if os.path.exists(filepath):
            with open(filepath, "rb") as f:
                pipelines[name] = pickle.load(f)

    return pipelines, feature_cols, pipeline_names


pipelines, feature_cols, pipeline_names = load_models()

if pipelines is None:
    st.error(
        "Pre-trained models not found! Run this command first:\n\n"
        "```\npython train_and_save.py\n```\n\n"
        "This trains all pipelines on Dataset-2 and saves them to the `models/` folder."
    )
    st.stop()

st.success(f"{len(pipelines)} pre-trained pipelines loaded. Ready!")

# ============================================================
# Sidebar: pipeline selection
# ============================================================
st.sidebar.header("Select Pipeline")
pipeline_name = st.sidebar.selectbox("Pipeline:", pipeline_names)
st.sidebar.markdown("---")

pipe = pipelines[pipeline_name]
st.sidebar.markdown(f"**Scaler:** `{type(pipe['scaler']).__name__}`")
st.sidebar.markdown(f"**Selector:** `{type(pipe['selector']).__name__ if pipe['selector'] else 'None (all 77 features)'}`")
st.sidebar.markdown(f"**Classifier:** `{type(pipe['classifier']).__name__}`")

# ============================================================
# Main: file upload (ALWAYS visible)
# ============================================================
st.markdown("---")
st.markdown("## Upload a PLY File")

uploaded_file = st.file_uploader(
    "Drag and drop a .ply file here, or click Browse files",
    type=["ply"],
)

if uploaded_file is not None:
    # 1. Parse
    raw_bytes = uploaded_file.read()
    raw_pts = parse_ply_bytes(raw_bytes)

    if len(raw_pts) == 0:
        st.error("Could not parse the PLY file. Check the format.")
        st.stop()

    pts = clean_points(raw_pts)
    st.info(f"Loaded **{len(raw_pts):,}** points — **{len(pts):,}** after cleaning")

    col_viz, col_result = st.columns([1, 1])

    # 2. 3D visualization
    with col_viz:
        st.markdown("### 3D Point Cloud")
        n_vis = min(5000, len(pts))
        vis = pts[np.random.RandomState(42).choice(len(pts), n_vis, replace=False)]
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(vis[:, 0], vis[:, 1], vis[:, 2], s=0.4, alpha=0.5, c='steelblue')
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.set_title(uploaded_file.name)
        st.pyplot(fig)
        plt.close(fig)

    # 3. Predict
    with col_result:
        st.markdown("### Classification Result")

        with st.spinner("Extracting features..."):
            np.random.seed(42)
            feats = extract_all_features(pts)
            X_new = np.array([[feats[c] for c in feature_cols]])

        X_sc = pipe["scaler"].transform(X_new)
        if pipe["selector"] is not None:
            X_sc = pipe["selector"].transform(X_sc)
        pred = pipe["classifier"].predict(X_sc)[0]

        label = "FEASIBLE" if pred == 1 else "INFEASIBLE"

        if pred == 1:
            st.success(f"## Prediction: **{label}**")
        else:
            st.error(f"## Prediction: **{label}**")

        st.markdown(f"**Pipeline:** {pipeline_name}")
        st.markdown(f"**Points used:** {len(pts):,}")

    # 4. Feature details
    with st.expander("View all 77 extracted features"):
        feat_df = pd.DataFrame([feats]).T
        feat_df.columns = ['Value']
        st.dataframe(feat_df, height=500, use_container_width=True)

else:
    st.markdown("---")
    st.markdown(
        "**How to use:**\n"
        "1. Select a classification pipeline from the sidebar\n"
        "2. Upload a `.ply` point cloud file above\n"
        "3. View the 3D visualization and classification result"
    )
