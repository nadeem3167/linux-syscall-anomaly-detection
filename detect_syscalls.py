#!/usr/bin/env python3
"""
detect_syscalls.py

Complete, patched host-anomaly detection script for coursework.

Features:
- Robust syscall parsing from varied strace formats.
- Prefer .sys syscall-only files; fallback to .txt/.log/.strace.
- Feature extraction: unigram (syscall frequency) + optional bigrams.
- Remove near-zero-variance features (VarianceThreshold).
- PCA dimensionality reduction with safe n_components.
- Mahalanobis baseline computed in PCA space with z-scoring, std-flooring, and regularization.
- Diagnostic prints and CSV outputs saved to results/.
Usage:
  python3 detect_syscalls.py           # runs synthetic demo
  python3 detect_syscalls.py --real    # uses benign_traces/ and test_traces/
Dependencies:
  numpy scipy pandas scikit-learn
Install inside a venv:
  python3 -m venv venv
  source venv/bin/activate
  pip install numpy scipy pandas scikit-learn matplotlib
"""
import os
import re
import argparse
import random
import numpy as np
import pandas as pd
from collections import Counter
from scipy.linalg import pinv
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, roc_auc_score

# -------- parsing ----------
SYSCALL_TOKEN_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)\(')

def parse_strace_file(path):
    """
    Return list of syscall tokens parsed from a strace output or plain syscall file.
    """
    syscalls = []
    try:
        with open(path, 'r', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # plain syscall-only token per line
                if re.fullmatch(r'[a-z0-9_]+', line):
                    syscalls.append(line)
                    continue
                m = SYSCALL_TOKEN_RE.search(line)
                if m:
                    syscalls.append(m.group(1))
    except Exception as e:
        print(f"[ERROR] reading {path}: {e}")
    return syscalls

def load_traces_from_folder(folder):
    """
    Prefer .sys files; otherwise accept .txt/.log/.strace or other files.
    Returns (list_of_sequences, list_of_filenames).
    """
    traces = []
    names = []
    if not os.path.isdir(folder):
        return traces, names

    files = sorted(os.listdir(folder))
    selected = []
    seen_bases = set()
    # prefer .sys
    for fname in files:
        if fname.endswith('.sys'):
            selected.append(fname)
            seen_bases.add(os.path.splitext(fname)[0])
    # include other text files if no .sys counterpart
    for fname in files:
        base, ext = os.path.splitext(fname)
        if base in seen_bases:
            continue
        if ext in ('.txt', '.log', '.strace', ''):
            selected.append(fname)

    empty_files = []
    for fname in selected:
        path = os.path.join(folder, fname)
        if not os.path.isfile(path):
            continue
        seq = parse_strace_file(path)
        if not seq:
            empty_files.append(fname)
        else:
            traces.append(seq)
            names.append(fname)

    if empty_files:
        print(f"[WARN] these files in '{folder}' parsed empty or contained no syscall tokens:")
        for fn in empty_files:
            print("  -", fn)
    print(f"[INFO] Loaded {len(traces)} parsed traces from '{folder}' (candidates: {len(selected)})")
    return traces, names

# -------- features ----------
def build_vocabulary(list_of_sequences, top_k=None):
    c = Counter()
    for seq in list_of_sequences:
        c.update(seq)
    return [name for name, _ in c.most_common(top_k)]

def extract_unigram_freq(seq, vocab):
    c = Counter(seq)
    vec = np.array([c.get(s, 0) for s in vocab], dtype=float)
    total = vec.sum()
    return (vec / total) if total > 0 else vec

def build_bigram_vocab(list_of_sequences, top_k=None):
    c = Counter()
    for seq in list_of_sequences:
        c.update(zip(seq, seq[1:]))
    return [pair for pair, _ in c.most_common(top_k)]

def extract_bigram_freq(seq, bigram_vocab):
    c = Counter(zip(seq, seq[1:])) if len(seq) > 1 else Counter()
    vec = np.array([c.get(b, 0) for b in bigram_vocab], dtype=float)
    total = vec.sum()
    return (vec / total) if total > 0 else vec

def build_feature_matrix(traces, vocab, bigram_vocab=None):
    X = []
    for seq in traces:
        u = extract_unigram_freq(seq, vocab)
        if bigram_vocab is not None and len(bigram_vocab) > 0:
            b = extract_bigram_freq(seq, bigram_vocab)
            x = np.concatenate([u, b])
        else:
            x = u
        X.append(x)
    return np.array(X)

# -------- Mahalanobis baseline ----------
class MahalanobisBaseline:
    def __init__(self, regularize=1e-2):
        self.mean = None
        self.std = None
        self.cov_inv = None
        self.regularize = regularize
        self._cov = None
        self._cond = None

    def fit(self, X):
        """
        Fit baseline using z-scored features and apply std-floor to avoid numerical blow-up.
        """
        if X.size == 0:
            raise ValueError("Empty training data")
        self.mean = np.mean(X, axis=0)
        raw_std = np.std(X, axis=0)
        # choose minimum std floor to avoid division by near-zero
        min_std = 1e-2
        med = np.median(raw_std[raw_std > 0]) if np.any(raw_std > 0) else None
        if med is not None:
            min_std = max(min_std, med * 0.01)
        self.std = np.where(raw_std < min_std, min_std, raw_std) + 1e-12

        Xz = (X - self.mean) / self.std
        cov = np.cov(Xz, rowvar=False)
        cov += np.eye(cov.shape[0]) * max(self.regularize, 1e-2)
        try:
            self.cov_inv = np.linalg.inv(cov)
        except Exception:
            self.cov_inv = pinv(cov)
        self._cov = cov
        try:
            eig = np.linalg.eigvalsh(cov)
            self._cond = float(eig.max() / (eig.min() + 1e-12))
        except Exception:
            self._cond = None

    def score(self, x):
        if self.mean is None or self.cov_inv is None:
            raise ValueError("Model not fitted")
        xz = (x - self.mean) / self.std
        diff = xz
        return float(diff.T.dot(self.cov_inv).dot(diff))

# -------- threshold & evaluation ----------
def pick_threshold(distances, percentile=95):
    return float(np.percentile(distances, percentile))

def evaluate_preds(y_true, y_pred, scores=None):
    out = {'accuracy': float(accuracy_score(y_true, y_pred))}
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', pos_label=1)
    out.update({'precision': float(p), 'recall': float(r), 'f1': float(f1)})
    if scores is not None:
        try:
            out['roc_auc'] = float(roc_auc_score(y_true, scores))
        except Exception:
            out['roc_auc'] = None
    return out

# -------- synthetic trace generator ----------
COMMON_SYSCALLS = [
    'read', 'write', 'open', 'close', 'stat', 'fstat', 'lseek', 'mmap', 'munmap',
    'brk', 'rt_sigaction', 'rt_sigprocmask', 'ioctl', 'pread64', 'pwrite64',
    'access', 'pipe', 'select', 'nanosleep', 'getpid', 'socket', 'connect',
    'accept', 'bind', 'listen', 'recvfrom', 'sendto', 'fork', 'execve', 'exit_group'
]
RARE_SYSCALLS = ['ptrace', 'chroot', 'reboot', 'kexec_load', 'init_module', 'delete_module']

def generate_synthetic_trace(length=200, anomalous=False):
    seq = []
    for _ in range(length):
        if anomalous:
            r = random.random()
            if r < 0.15:
                seq.append(random.choice(RARE_SYSCALLS))
            elif r < 0.6:
                seq.append(random.choice(COMMON_SYSCALLS))
            else:
                seq.append(random.choice(['execve', 'ptrace', 'open', 'socket']))
        else:
            r = random.random()
            if r < 0.9:
                seq.append(random.choice(COMMON_SYSCALLS))
            else:
                seq.append(random.choice(RARE_SYSCALLS))
    return seq

# -------- synthetic demo pipeline ----------
def run_synthetic_demo():
    random.seed(42)
    np.random.seed(42)
    benign_traces = [generate_synthetic_trace(200, False) for _ in range(50)]
    test_benign = [generate_synthetic_trace(200, False) for _ in range(20)]
    test_anom = [generate_synthetic_trace(200, True) for _ in range(20)]

    vocab = build_vocabulary(benign_traces, top_k=60)
    bigram_vocab = build_bigram_vocab(benign_traces, top_k=30)

    X_train = build_feature_matrix(benign_traces, vocab, bigram_vocab)
    X_test_benign = build_feature_matrix(test_benign, vocab, bigram_vocab)
    X_test_anom = build_feature_matrix(test_anom, vocab, bigram_vocab)

    baseline = MahalanobisBaseline(regularize=1e-2)
    baseline.fit(X_train)
    train_dist = np.array([baseline.score(x) for x in X_train])
    print("train dist min/mean/max:", train_dist.min(), train_dist.mean(), train_dist.max())
    threshold = pick_threshold(train_dist, 95)

    test_X = np.vstack([X_test_benign, X_test_anom])
    y_true = np.array([0] * len(X_test_benign) + [1] * len(X_test_anom))
    scores = np.array([baseline.score(x) for x in test_X])
    y_pred = (scores > threshold).astype(int)

    metrics = evaluate_preds(y_true, y_pred, scores=scores)
    print("Synthetic demo metrics:", metrics)
    df = pd.DataFrame({'true': y_true, 'score': scores, 'pred': y_pred})
    print(df.head(10).to_string(index=False))

# -------- real mode pipeline (VarThresh + PCA + Mahalanobis) ----------
def run_real_mode():
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.decomposition import PCA

    benign_traces, benign_names = load_traces_from_folder('benign_traces')
    test_traces, test_names = load_traces_from_folder('test_traces')

    if len(benign_traces) < 5:
        print("Need at least 5 parsed benign traces in './benign_traces'. Falling back to synthetic demo.")
        run_synthetic_demo()
        return

    vocab = build_vocabulary(benign_traces, top_k=80)
    bigram_vocab = build_bigram_vocab(benign_traces, top_k=40)
    X_train = build_feature_matrix(benign_traces, vocab, bigram_vocab)

    # 1) Remove near-zero variance features
    var_thresh = 1e-4
    selector = VarianceThreshold(threshold=var_thresh)
    try:
        X_train_sel = selector.fit_transform(X_train)
        kept_idx = selector.get_support(indices=True)
    except Exception as e:
        print("[WARN] VarianceThreshold failed:", e)
        X_train_sel = X_train
        kept_idx = np.arange(X_train.shape[1])

    print(f"[INFO] Original feature dim: {X_train.shape[1]}, after VarThresh: {X_train_sel.shape[1]} (threshold={var_thresh})")

    # 2) PCA with safe n_components
    n_samples, n_features = X_train_sel.shape[0], X_train_sel.shape[1]
    max_allowed = max(1, min(n_samples - 1, n_features))
    desired = 12
    n_components = min(desired, max_allowed)
    pca = PCA(n_components=n_components, svd_solver='auto', random_state=42)
    X_train_pca = pca.fit_transform(X_train_sel)
    explained_sum = float(np.sum(pca.explained_variance_ratio_))
    print(f"[INFO] PCA reduced to {n_components} components (n_samples={n_samples}, n_features={n_features}). Explained variance sum: {explained_sum:.4f}")

    # 3) Fit Mahalanobis baseline in PCA space
    baseline = MahalanobisBaseline(regularize=1e-2)
    baseline.fit(X_train_pca)
    train_dist = np.array([baseline.score(x) for x in X_train_pca])
    print("Training distances (min/mean/max):", train_dist.min(), train_dist.mean(), train_dist.max())
    print("Covariance condition number (approx):", getattr(baseline, '_cond', None))
    print("Train mean (first 8):", baseline.mean[:8])
    print("Train std (first 8):", baseline.std[:8])
    threshold = pick_threshold(train_dist, percentile=95) if 'percentile' in globals() else pick_threshold(train_dist, 95)

    # 4) Build test matrix, apply same selector and PCA transform
    y_true = []
    X_test = []
    names = []
    for name, seq in zip(test_names, test_traces):
        ln = name.lower()
        label = 1 if (ln.startswith('anom') or ln.startswith('attack') or ln.startswith('mal')) else 0
        u = extract_unigram_freq(seq, vocab)
        b = extract_bigram_freq(seq, bigram_vocab) if bigram_vocab else np.array([])
        vec = np.concatenate([u, b]) if b.size else u

        # apply same feature selection
        if vec.shape[0] == X_train.shape[1]:
            vec_sel = vec[kept_idx]
        else:
            vec_sel = vec

        # transform with PCA
        vec_pca = pca.transform(vec_sel.reshape(1, -1))[0]
        X_test.append(vec_pca)
        y_true.append(label)
        names.append(name)

    if len(X_test) == 0:
        print("[INFO] No parsed test traces found in './test_traces'. Only training baseline computed.")
        print("Threshold:", threshold)
        return

    X_test = np.array(X_test)
    y_true = np.array(y_true)
    scores = np.array([baseline.score(x) for x in X_test])
    scores_display = np.clip(scores, a_min=None, a_max=1e6)
    y_pred = (scores > threshold).astype(int)
    metrics = evaluate_preds(y_true, y_pred, scores=scores)
    print("Threshold:", threshold)
    print("Metrics:", metrics)

    df = pd.DataFrame({'name': names, 'true': y_true, 'score': scores, 'pred': y_pred})
    os.makedirs('results', exist_ok=True)
    out_csv = 'results/detection_results_pca.csv'
    df.to_csv(out_csv, index=False)
    print("Saved results to", out_csv)
    print(df.to_string(index=False))
    if X_test.shape[0] > 0:
        print("Sample test PCA vector (first 10 dims):", X_test[0][:10])
        print("Corresponding score (clamped for display):", scores_display[0])
    return

# -------- main ----------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Host anomaly detection demo")
    parser.add_argument('--real', action='store_true', help='Use traces in ./benign_traces and ./test_traces')
    args = parser.parse_args()
    if args.real:
        run_real_mode()
    else:
        run_synthetic_demo()

