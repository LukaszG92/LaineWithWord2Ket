"""
main.py
=======
Orchestratore della pipeline completa.

Struttura del confronto (coerente con la relazione tecnica):

  [QK-FW]  Circuiti Laine (Eq.35) + Word2Ket + SVC precomputed
           → oggetto principale: stiamo davvero valutando Laine + Word2Ket
  [QK-PH]  Phase kernel analitico + Word2Ket + SVC precomputed
           → ablation study: isola il contributo del circuito quantistico
  [CL-SVC] TF-IDF word n-grams + LinearSVC
           → baseline classico forte (Davidson 2017)

La domanda scientifica che questo esperimento risponde è:
  1. QK-FW vs QK-PH: il circuito di Laine aggiunge qualcosa rispetto
     alla versione classicamente calcolata dello stesso kernel?
  2. QK-FW vs CL-SVC: la rappresentazione Word2Ket nello spazio di
     Hilbert è competitiva con un baseline classico forte?

Basato su:
  - Laine (2026), OA J Applied Sci Technol, 4(1), 01-19
  - Havlíček et al. (2019), Nature 567, 209-212
  - Panahi et al. (2020), word2ket, ICLR 2020
  - Davidson et al. (2017), ICWSM
"""

import time
import warnings
import numpy as np

warnings.filterwarnings('ignore')
np.random.seed(42)

from dataset          import load_dataset, dataset_summary
from text_embedder    import TextEmbedder
from word2ket_encoder import Word2KetEncoder
from phase_kernel     import phase_kernel_matrix, kernel_stats
from quantum_kernels  import QuantumKernels
from evaluation       import cross_validate, print_results


# ─── Configurazione ───────────────────────────────────────────────────────────

N_FACTORS         = 6       # invariato
EMBED_DIM         = 2 ** N_FACTORS
N_FOLDS           = 2       # 3 → 5: stima più stabile
SVC_C             = 10.0
CL_C              = 1.0
KTA_ITER          = 5      # 5 → 30: ottimizzazione completa
SHOTS             = 256    # 256 → 2048: shot noise ridotto 3×
SAMPLES_PER_CLASS = 10     # 20 → 100: dataset completo (200 totali)
CSV_PATH          = "../dataset/labeled_data.csv"

def box(title: str):
    print(f"\n{'='*72}")
    print(f"  {title}")
    print(f"{'='*72}")


# ─── Run ──────────────────────────────────────────────────────────────────────

def run():
    t_start = time.time()

    box("QUANTUM KERNEL CLASSIFICATION — HATE SPEECH DETECTION")
    print(f"""
  Domanda scientifica:
    1. I circuiti di Laine (Eq.35) + Word2Ket sono efficaci per
       hate speech detection? [QK-FW vs CL-SVC]
    2. Il circuito quantistico aggiunge qualcosa rispetto alla versione
       classicamente calcolata dello stesso kernel? [QK-FW vs QK-PH]

  Modelli:
    [QK-FW]  Factor-Wise Kernel — circuiti Laine Eq.35
             K_FW(a,b) = ∏ Re(<v_i^a | v_i^b>)   [{N_FACTORS} qubit, 2 per circuito]
    [QK-PH]  Phase Kernel — calcolo analitico (ablation)
             K_PH(a,b) = |∏ <v_i^a | v_i^b>|²    [0 circuiti]
    [CL-SVC] TF-IDF word(1,2) + LinearSVC         [baseline classico]

  Valutazione: {N_FOLDS}-Fold Stratified CV — pipeline anti-leakage
    Ogni fold ri-fitta: TextEmbedder + Word2Ket/KTA + ClassicalBaseline
    """)

    # ── 1. Dataset ────────────────────────────────────────────────────────────
    box("FASE 1: DATASET")
    texts, labels = load_dataset(csv_path=CSV_PATH, n_per_class=SAMPLES_PER_CLASS)
    dataset_summary(texts, labels)

    # ── 2. Statistiche embedding (overview sul dataset completo) ──────────────
    box("FASE 2: STATISTICHE EMBEDDING — overview (non usato in CV)")
    print("  Nota: questo fit è solo descrittivo. Nella CV ogni fold usa\n"
          "  un embedder fittato separatamente solo su train.\n")

    embedder_ov = TextEmbedder(target_dim=EMBED_DIM)
    X_all, info = embedder_ov.fit_transform(texts)

    print(f"  TF-IDF vocab:       {info['vocab_size']} features")
    print(f"  SVD components:     {info['svd_components']}")
    print(f"  Varianza spiegata:  {info['variance_explained']:.1%}")
    print(f"  Shape:              {X_all.shape}")

    from sklearn.metrics.pairwise import cosine_similarity
    cos_sim = cosine_similarity(X_all)
    mask = ~np.eye(len(labels), dtype=bool)
    m00  = np.outer(labels == 0, labels == 0) & mask
    m11  = np.outer(labels == 1, labels == 1) & mask
    m01  = np.outer(labels == 0, labels == 1)

    print(f"\n  Separabilità cosine TF-IDF:")
    print(f"    Intra non-hate: {np.mean(cos_sim[m00]):.4f}")
    print(f"    Intra hate:     {np.mean(cos_sim[m11]):.4f}")
    print(f"    Inter-classe:   {np.mean(cos_sim[m01]):.4f}")
    print(f"    Gap:            "
          f"{(np.mean(cos_sim[m00]) + np.mean(cos_sim[m11])) / 2 - np.mean(cos_sim[m01]):.4f}")

    # ── 3. Statistiche kernel (overview) ─────────────────────────────────────
    box("FASE 3: STATISTICHE KERNEL — overview (non usato in CV)")
    print("  Nota: stesso caveat. Solo per confronto visivo QK-FW vs QK-PH.\n")

    enc_ov = Word2KetEncoder(N_FACTORS, complex_phase=True)
    enc_ov.fit_kta(X_all, labels, n_iter=KTA_ITER, verbose=True)
    kets_all = enc_ov.encode_batch(X_all)

    # Phase kernel (veloce, per overview)
    K_ph_all = phase_kernel_matrix(kets_all)
    stats_ph = kernel_stats(K_ph_all, labels)
    print(f"\n  QK-PH (phase, analitico):")
    print(f"    Off-diagonal: mean={stats_ph['mean']:.4f}  std={stats_ph['std']:.4f}")
    print(f"    Gap:          {stats_ph['gap']:.4f}  "
          f"({'BUONO' if stats_ph['gap'] > 0.02 else 'basso'})")

    # Factor-wise kernel (overview, con circuiti)
    print(f"\n  QK-FW (factor-wise, circuiti Laine) — calcolo overview...")
    qk_ov   = QuantumKernels(shots=SHOTS)
    K_fw_all = qk_ov.compute_fw(kets_all, label="QK-FW overview")
    stats_fw = kernel_stats(K_fw_all, labels)
    print(f"\n  QK-FW (factor-wise, circuiti Laine):")
    print(f"    Off-diagonal: mean={stats_fw['mean']:.4f}  std={stats_fw['std']:.4f}")
    print(f"    Gap:          {stats_fw['gap']:.4f}  "
          f"({'BUONO' if stats_fw['gap'] > 0.02 else 'basso'})")

    print(f"\n  Confronto separabilità overview:")
    print(f"    QK-FW gap = {stats_fw['gap']:.4f} | "
          f"QK-PH gap = {stats_ph['gap']:.4f}")
    print(f"    (differenza attribuibile alle fasi complesse e al prodotto tensoriale)")

    # ── 4. Cross-Validation ───────────────────────────────────────────────────
    box(f"FASE 4: {N_FOLDS}-FOLD STRATIFIED CV — pipeline anti-leakage")
    print(f"  Per ogni fold: TF-IDF + KTA fittati SOLO su train.\n"
          f"  QK-FW usa i circuiti di Laine (Eq.35) per calcolare K_tr e K_te.\n")

    t_cv = time.time()
    results = cross_validate(
        texts        = texts,
        labels       = labels,
        n_factors    = N_FACTORS,
        embed_dim    = EMBED_DIM,
        n_splits     = N_FOLDS,
        svc_C        = SVC_C,
        kta_iter     = KTA_ITER,
        cl_C         = CL_C,
        shots        = SHOTS,
        verbose      = True,
    )
    t_cv = time.time() - t_cv

    # ── 5. Riepilogo ──────────────────────────────────────────────────────────
    box("FASE 5: RIEPILOGO COMPARATIVO")
    print_results(results, n_splits=N_FOLDS)
    print(f"\n  Tempo totale CV: {t_cv:.1f}s")

    # ── 6. Risorse quantistiche ───────────────────────────────────────────────
    box("RISORSE QUANTISTICHE")
    n_tr_approx = int(len(labels) * (N_FOLDS - 1) / N_FOLDS)
    n_te_approx = len(labels) - n_tr_approx
    n_circ_tr   = n_tr_approx * (n_tr_approx + 1) // 2 * N_FACTORS
    n_circ_te   = n_te_approx * n_tr_approx * N_FACTORS

    print(f"""
  Configurazione:
    Testi:           {len(labels)} (dataset Davidson 2017, bilanciato)
    Embedding:       TF-IDF char(3,6) + SVD → dim {EMBED_DIM}
    Word2Ket:        {N_FACTORS} fattori, fasi complesse
    Shots:           {SHOTS}

  Circuiti per fold (QK-FW, Laine Eq.35):
    K_tr (~{n_tr_approx}×{n_tr_approx}): ~{n_circ_tr} circuiti da 2 qubit
    K_te (~{n_te_approx}×{n_tr_approx}):  ~{n_circ_te} circuiti da 2 qubit
    Totale per fold:  ~{n_circ_tr + n_circ_te} circuiti

  QK-PH: 0 circuiti (calcolo analitico classico — ablation)

  Scalabilità (sentence transformer 768-dim, n=10):
    Qubit per circuito FW: 2 (invariato rispetto a questa demo)
    Circuiti per coppia:   10 (= n_factors)
    Compatibile con IBM Falcon (27 qubit), Eagle (127 qubit)
    """)

    box("FINE")
    print(f"  Tempo totale: {time.time() - t_start:.1f}s\n")


if __name__ == "__main__":
    run()
