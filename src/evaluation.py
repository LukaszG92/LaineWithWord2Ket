"""
evaluation.py
=============
Pipeline di valutazione Stratified K-Fold con tre modelli:

  [QK-FW]  Factor-Wise Kernel (circuiti Laine Eq.35) + SVC precomputed
           → oggetto principale dello studio: Laine + Word2Ket
  [QK-PH]  Phase Kernel (calcolo classico analitico) + SVC precomputed
           → ablation: cosa aggiunge il circuito rispetto alla versione analitica?
  [CL-SVC] TF-IDF word n-grams + LinearSVC
           → baseline classico forte

DESIGN ANTI-LEAKAGE
───────────────────
Per ogni fold, l'intera pipeline viene re-fittata SOLO sui dati di training:

  train_texts ──→ fit(TextEmbedder)     ──→ X_tr   (N_tr × d)
  test_texts  ──→ transform(embedder)   ──→ X_te   (N_te × d)
  X_tr, y_tr  ──→ fit_kta(W2KEncoder)  ──→ encoder fittato su train
  X_tr        ──→ encode_batch          ──→ kets_tr
  X_te        ──→ encode_batch          ──→ kets_te

  kets_tr            ──→ compute_fw(gram)  ──→ K_fw_tr (N_tr × N_tr)
  kets_te, kets_tr   ──→ compute_fw(rect)  ──→ K_fw_te (N_te × N_tr)
  kets_tr            ──→ phase_kernel_matrix ──→ K_ph_tr
  kets_te, kets_tr   ──→ phase_kernel_matrix ──→ K_ph_te

  train_texts, y_tr  ──→ ClassicalBaseline.fit
  test_texts         ──→ ClassicalBaseline.predict → y_pred_cl
"""

import numpy as np
import time
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, f1_score,
                              precision_score, recall_score,
                              confusion_matrix)

from text_embedder      import TextEmbedder
from word2ket_encoder   import Word2KetEncoder
from quantum_kernels    import QuantumKernels
from phase_kernel       import phase_kernel_matrix
from classical_baseline import ClassicalBaseline


# ─── Metriche ────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        'acc':  float(accuracy_score(y_true, y_pred)),
        'f1':   float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'prec': float(precision_score(y_true, y_pred, average='weighted', zero_division=0)),
        'rec':  float(recall_score(y_true, y_pred, average='weighted', zero_division=0)),
        'cm':   confusion_matrix(y_true, y_pred),
    }


def aggregate_folds(fold_metrics: list) -> tuple:
    keys = [k for k in fold_metrics[0] if k != 'cm']
    avg  = {k: float(np.mean([m[k] for m in fold_metrics])) for k in keys}
    std  = {k: float(np.std ([m[k] for m in fold_metrics])) for k in keys}
    return avg, std


# ─── CV principale ────────────────────────────────────────────────────────────

def cross_validate(texts: list,
                   labels: np.ndarray,
                   n_factors:    int   = 5,
                   embed_dim:    int   = 32,
                   n_splits:     int   = 5,
                   svc_C:        float = 10.0,
                   kta_iter:     int   = 30,
                   cl_C:         float = 1.0,
                   shots:        int   = 2048,
                   random_state: int   = 42,
                   verbose:      bool  = True) -> dict:
    """
    Stratified K-Fold CV anti-leakage con QK-FW, QK-PH e CL-SVC.

    Ogni fold ri-fitta completamente TextEmbedder, Word2KetEncoder (KTA)
    e ClassicalBaseline solo sui dati di training del fold corrente.

    Parameters
    ----------
    texts        : list[str]   — testi già puliti
    labels       : np.ndarray  — etichette binarie (0/1)
    n_factors    : int         — fattori Word2Ket (= qubit per circuito FW)
    embed_dim    : int         — dimensione embedding TF-IDF+SVD (= 2^n_factors)
    n_splits     : int         — numero di fold
    svc_C        : float       — C per SVC con kernel precomputed
    kta_iter     : int         — iterazioni KTA per fold
    cl_C         : float       — C per LinearSVC baseline
    shots        : int         — shots per circuito Qiskit (QK-FW)
    random_state : int
    verbose      : bool

    Returns
    -------
    dict con chiavi:
      'qk_fw'       : (avg, std)
      'qk_ph'       : (avg, std)
      'classical'   : (avg, std)
      'fold_details': list
      'timing'      : dict
    """
    texts  = list(texts)
    labels = np.array(labels)
    skf    = StratifiedKFold(n_splits=n_splits, shuffle=True,
                              random_state=random_state)
    qk     = QuantumKernels(shots=shots)

    fw_folds, ph_folds, cl_folds = [], [], []
    fold_details = []
    times_fw, times_ph, times_cl = [], [], []

    for fold_idx, (train_idx, test_idx) in \
            enumerate(skf.split(texts, labels), 1):

        if verbose:
            print(f"\n{'─'*64}")
            print(f"  FOLD {fold_idx}/{n_splits}  "
                  f"(train={len(train_idx)}, test={len(test_idx)})")
            print(f"{'─'*64}")

        train_texts = [texts[i] for i in train_idx]
        test_texts  = [texts[i] for i in test_idx]
        y_tr = labels[train_idx]
        y_te = labels[test_idx]

        # ── 1. TF-IDF Embedding (fit SOLO su train) ───────────────────────────
        if verbose:
            print(f"\n  [Embedding — fit su train]")
        embedder   = TextEmbedder(target_dim=embed_dim)
        X_tr, info = embedder.fit_transform(train_texts)
        X_te       = embedder.transform(test_texts)
        if verbose:
            print(f"    vocab={info['vocab_size']}  "
                  f"var_exp={info['variance_explained']:.1%}")

        # ── 2. KTA + Word2Ket (fit SOLO su train) ─────────────────────────────
        if verbose:
            print(f"\n  [Word2Ket KTA — fit su train]")
        encoder = Word2KetEncoder(n_factors=n_factors, complex_phase=True)
        encoder.fit_kta(X_tr, y_tr, n_iter=kta_iter, verbose=verbose)
        kets_tr = encoder.encode_batch(X_tr)
        kets_te = encoder.encode_batch(X_te)

        # ── 3. QK-FW: circuiti Laine ──────────────────────────────────────────
        if verbose:
            n_c_tr = len(train_idx) * (len(train_idx) + 1) // 2 * n_factors
            n_c_te = len(test_idx)  * len(train_idx) * n_factors
            print(f"\n  [QK-FW — Laine Eq.35 circuits]")
            print(f"    K_tr ({len(train_idx)}×{len(train_idx)}): {n_c_tr} circuiti")
            print(f"    K_te ({len(test_idx)}×{len(train_idx)}):  {n_c_te} circuiti")

        t0      = time.time()
        K_fw_tr = qk.compute_fw(kets_tr,           label="QK-FW K_tr")
        K_fw_te = qk.compute_fw(kets_te, kets_tr,  label="QK-FW K_te")
        t_fw    = time.time() - t0
        times_fw.append(t_fw)

        svc_fw = SVC(kernel='precomputed', C=svc_C, class_weight='balanced')
        svc_fw.fit(K_fw_tr, y_tr)
        y_pred_fw = svc_fw.predict(K_fw_te)
        fw_m = compute_metrics(y_te, y_pred_fw)
        fw_folds.append(fw_m)

        if verbose:
            cm = fw_m['cm']
            print(f"    Tempo: {t_fw:.1f}s | "
                  f"Acc={fw_m['acc']:.3f}  F1={fw_m['f1']:.3f} | "
                  f"TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")

        # ── 4. QK-PH: phase kernel analitico (ablation) ───────────────────────
        if verbose:
            print(f"\n  [QK-PH — Phase kernel analitico (ablation)]")

        t0      = time.time()
        K_ph_tr = phase_kernel_matrix(kets_tr)
        K_ph_te = phase_kernel_matrix(kets_te, kets_tr)
        t_ph    = time.time() - t0
        times_ph.append(t_ph)

        svc_ph = SVC(kernel='precomputed', C=svc_C, class_weight='balanced')
        svc_ph.fit(K_ph_tr, y_tr)
        y_pred_ph = svc_ph.predict(K_ph_te)
        ph_m = compute_metrics(y_te, y_pred_ph)
        ph_folds.append(ph_m)

        if verbose:
            cm = ph_m['cm']
            print(f"    Tempo: {t_ph:.3f}s | "
                  f"Acc={ph_m['acc']:.3f}  F1={ph_m['f1']:.3f} | "
                  f"TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")

        # ── 5. CL-SVC: baseline classico ──────────────────────────────────────
        if verbose:
            print(f"\n  [CL-SVC — TF-IDF word n-grams + LinearSVC]")

        t0 = time.time()
        baseline = ClassicalBaseline(C=cl_C)
        baseline.fit(train_texts, y_tr)
        y_pred_cl = baseline.predict(test_texts)
        t_cl = time.time() - t0
        times_cl.append(t_cl)

        cl_m = compute_metrics(y_te, y_pred_cl)
        cl_folds.append(cl_m)

        if verbose:
            cm = cl_m['cm']
            print(f"    Tempo: {t_cl:.3f}s | "
                  f"Acc={cl_m['acc']:.3f}  F1={cl_m['f1']:.3f} | "
                  f"TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")

        fold_details.append({
            'fold':      fold_idx,
            'train_idx': train_idx,
            'test_idx':  test_idx,
            'qk_fw':     fw_m,
            'qk_ph':     ph_m,
            'classical': cl_m,
        })

    fw_avg, fw_std = aggregate_folds(fw_folds)
    ph_avg, ph_std = aggregate_folds(ph_folds)
    cl_avg, cl_std = aggregate_folds(cl_folds)

    return {
        'qk_fw':       (fw_avg, fw_std),
        'qk_ph':       (ph_avg, ph_std),
        'classical':   (cl_avg, cl_std),
        'fold_details': fold_details,
        'timing': {
            'fw_mean': float(np.mean(times_fw)),
            'ph_mean': float(np.mean(times_ph)),
            'cl_mean': float(np.mean(times_cl)),
        },
    }


# ─── Stampa risultati ─────────────────────────────────────────────────────────

def print_results(results: dict, n_splits: int):
    """
    Stampa il riepilogo comparativo con interpretazione dei delta.

    Struttura del confronto:
      QK-FW vs QK-PH  → ablation: contributo del circuito Laine
      QK-FW vs CL-SVC → quantum advantage vs baseline classico
    """
    fw_avg, fw_std = results['qk_fw']
    ph_avg, ph_std = results['qk_ph']
    cl_avg, cl_std = results['classical']
    timing         = results['timing']

    print(f"\n  {n_splits}-Fold Stratified CV (anti-leakage):\n")
    print(f"  {'Modello':<34} {'Acc':>7} {'±':>5} {'F1':>7} {'±':>5} "
          f"{'Prec':>7} {'Rec':>7}")
    print(f"  {'─' * 74}")

    rows = [
        ('[QK-FW]  Laine circuits + SVC',    fw_avg, fw_std),
        ('[QK-PH]  Phase kernel + SVC',       ph_avg, ph_std),
        ('[CL-SVC] TF-IDF + LinearSVC',       cl_avg, cl_std),
    ]
    for name, avg, std in rows:
        marker = " *" if name.startswith('[QK') else "  "
        print(f" {marker}{name:<32} "
              f"{avg['acc']:>6.3f} {std['acc']:>5.3f}  "
              f"{avg['f1']:>6.3f} {std['f1']:>5.3f}  "
              f"{avg['prec']:>6.3f} {avg['rec']:>6.3f}")

    print(f"\n  {'─' * 74}")

    # Ablation: circuito Laine vs versione analitica
    d_fw_ph = fw_avg['f1'] - ph_avg['f1']
    print(f"\n  Ablation  QK-FW vs QK-PH :  ΔF1 = {d_fw_ph:+.4f}", end="  ")
    if abs(d_fw_ph) < 0.02:
        print("→ il circuito Laine è equivalente al calcolo analitico")
    elif d_fw_ph > 0:
        print("→ il circuito Laine migliora la separabilità")
    else:
        print("→ il rumore del simulatore degrada QK-FW rispetto a QK-PH")

    # Confronto quantum vs classical
    d_fw_cl = fw_avg['f1'] - cl_avg['f1']
    print(f"  Quantum vs Classical  :      ΔF1 = {d_fw_cl:+.4f}", end="  ")
    if abs(d_fw_cl) < 0.02:
        print("→ performance comparabile (risultato pubblicabile in ambito QNLP)")
    elif d_fw_cl > 0:
        print("→ quantum superiore al baseline classico")
    else:
        print("→ baseline classico superiore")

    # Tempi
    print(f"\n  Tempi medi per fold:")
    print(f"    QK-FW  (circuiti Laine): {timing['fw_mean']:>7.1f}s")
    print(f"    QK-PH  (analitico):      {timing['ph_mean']:>7.3f}s")
    print(f"    CL-SVC:                  {timing['cl_mean']:>7.3f}s")
