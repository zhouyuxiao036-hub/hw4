"""
Pre-train all pipelines and save models to disk.
Run this ONCE: python train_and_save.py
Then app.py can load models without needing Dataset-2.
"""
import os, pickle
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from scipy.stats import skew, kurtosis, zscore
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               ExtraTreesClassifier)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

# ---- Feature extraction (same as Q1-Q3) ----

def clean_points(points):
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
    except: hv, ha = 0.0, 0.0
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

# ---- Pipeline definitions ----
PIPELINE_DEFS = {
    "P01: RandomForest (balanced) + StandardScaler": {
        "scaler": StandardScaler(), "selector": None,
        "classifier": RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
    },
    "P02: GradientBoosting + StandardScaler": {
        "scaler": StandardScaler(), "selector": None,
        "classifier": GradientBoostingClassifier(n_estimators=200, random_state=42),
    },
    "P03: ExtraTrees (balanced) + StandardScaler": {
        "scaler": StandardScaler(), "selector": None,
        "classifier": ExtraTreesClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
    },
    "P04: SVM-RBF (balanced) + StandardScaler": {
        "scaler": StandardScaler(), "selector": None,
        "classifier": SVC(kernel='rbf', random_state=42, class_weight='balanced'),
    },
    "P05: KNN (k=5) + MinMaxScaler": {
        "scaler": MinMaxScaler(), "selector": None,
        "classifier": KNeighborsClassifier(n_neighbors=5),
    },
    "P06: LogisticRegression (balanced) + StandardScaler": {
        "scaler": StandardScaler(), "selector": None,
        "classifier": LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    },
    "P07: MLP (64-32) + StandardScaler": {
        "scaler": StandardScaler(), "selector": None,
        "classifier": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
    },
    "P08: RandomForest (balanced) + RobustScaler + PCA(20)": {
        "scaler": RobustScaler(), "selector": PCA(n_components=20),
        "classifier": RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
    },
    "P09: GradientBoosting + StandardScaler + ANOVA(20)": {
        "scaler": StandardScaler(), "selector": SelectKBest(f_classif, k=20),
        "classifier": GradientBoostingClassifier(n_estimators=200, random_state=42),
    },
    "P10: ExtraTrees (balanced) + RobustScaler": {
        "scaler": RobustScaler(), "selector": None,
        "classifier": ExtraTreesClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
    },
}

# ============================================================
# Main: extract features, train, save
# ============================================================
if __name__ == "__main__":
    np.random.seed(42)

    data_dir = "Dataset-2"
    feasible_dir = os.path.join(data_dir, "feasible")
    infeasible_dir = os.path.join(data_dir, "infeasible")

    feas_files = sorted([f for f in os.listdir(feasible_dir) if f.endswith('.ply')])
    infeas_files = sorted([f for f in os.listdir(infeasible_dir) if f.endswith('.ply')])

    records, labels = [], []

    print(f"Extracting features from {len(feas_files)} feasible files...")
    for i, fname in enumerate(feas_files):
        with open(os.path.join(feasible_dir, fname), 'r') as fh:
            for _ in range(7): fh.readline()
            pts = [[float(x) for x in line.split()] for line in fh if len(line.split()) == 3]
        records.append(extract_all_features(clean_points(np.array(pts))))
        labels.append(1)
        if (i+1) % 50 == 0: print(f"  {i+1}/{len(feas_files)}")

    print(f"Extracting features from {len(infeas_files)} infeasible files...")
    for i, fname in enumerate(infeas_files):
        with open(os.path.join(infeasible_dir, fname), 'r') as fh:
            for _ in range(7): fh.readline()
            pts = [[float(x) for x in line.split()] for line in fh if len(line.split()) == 3]
        records.append(extract_all_features(clean_points(np.array(pts))))
        labels.append(0)
        if (i+1) % 50 == 0: print(f"  {i+1}/{len(infeas_files)}")

    df = pd.DataFrame(records)
    feature_cols = list(df.columns)
    X = df.values
    y = np.array(labels)

    print(f"\nFeature matrix: {X.shape}")
    print(f"Training {len(PIPELINE_DEFS)} pipelines...")

    # Train each pipeline and save
    os.makedirs("models", exist_ok=True)

    for name, cfg in PIPELINE_DEFS.items():
        sc = cfg["scaler"]
        X_sc = sc.fit_transform(X)

        sel = cfg["selector"]
        if sel is not None:
            X_sel = sel.fit_transform(X_sc, y)
        else:
            X_sel = X_sc

        clf = cfg["classifier"]
        clf.fit(X_sel, y)

        pipe_data = {"scaler": sc, "selector": sel, "classifier": clf}
        safe_name = name.replace(":", "").replace("/", "").replace(" ", "_")
        filepath = os.path.join("models", f"{safe_name}.pkl")
        with open(filepath, "wb") as f:
            pickle.dump(pipe_data, f)
        print(f"  Saved: {filepath}")

    # Save feature column order
    with open(os.path.join("models", "feature_cols.pkl"), "wb") as f:
        pickle.dump(feature_cols, f)

    # Save pipeline names list
    with open(os.path.join("models", "pipeline_names.pkl"), "wb") as f:
        pickle.dump(list(PIPELINE_DEFS.keys()), f)

    print(f"\nDone! All models saved to models/ directory.")
    print("You can now run: streamlit run app.py")
