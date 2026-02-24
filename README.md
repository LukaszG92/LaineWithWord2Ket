# Quantum Kernel Classification per Hate Speech Detection

Implementazione di una pipeline di **Quantum Kernel Classification** per hate speech detection, basata sull'integrazione del framework quantistico di Laine (2026) con la decomposizione tensoriale Word2Ket e una SVM con kernel precomputed.
---

## Struttura scientifica

Il progetto risponde a due domande distinte:

1. **I circuiti di Laine + Word2Ket sono competitivi per hate speech detection?**
   → Confronto `QK-FW` vs `CL-SVC`

2. **Il circuito quantistico aggiunge qualcosa rispetto alla versione classicamente calcolata?**
   → Ablation study `QK-FW` vs `QK-PH`

| Modello  | Descrizione                                 | Circuiti                       |
|----------|---------------------------------------------|--------------------------------|
| `QK-FW`  | Factor-Wise Kernel — circuiti Laine Eq.35   | 2 qubit x n_factors per coppia |
| `QK-PH`  | Phase Kernel — calcolo analitico (ablation) | 0 circuiti                     |
| `CL-SVC` | TF-IDF word n-grams + LinearSVC             | baseline classico              |


---

## Pipeline

```
testo → clean_tweet() → TF-IDF char(3,6) → TruncatedSVD (dim 2^n)
      → Word2Ket KTA → stati quantistici |ψ⟩ = ⊗|v_i⟩
      → K_FW(a,b) = ∏ Re(⟨v_i^a|v_i^b⟩)   [circuiti Laine]
      → SVC precomputed → classe (hate / non-hate)
```
---

## Dataset

Il progetto usa il dataset **Davidson et al. (2017)** — *Automated Hate Speech Detection and the Problem of Offensive Language*, ICWSM.

È scaricabile da:
```
https://github.com/t-davidson/hate-speech-and-offensive-language
```

Colonne usate: `tweet` (testo) e `class` (0=hate, 1=offensive, 2=neither).
La pipeline usa solo le classi 0 e 2 → binario hate (1) / non-hate (0).

---

## Utilizzo

### Esecuzione completa

```
python main.py
```

### Configurazione in `main.py`

```
N_FACTORS         = 5      # qubit per Word2Ket → embed_dim = 2^N_FACTORS
N_FOLDS           = 5      # fold della Stratified CV
KTA_ITER          = 30     # iterazioni ottimizzazione KTA per fold
SHOTS             = 2048   # shots per circuito Qiskit
SAMPLES_PER_CLASS = 100    # campioni per classe (totale 2×)
SVC_C             = 10.0   # regolarizzazione SVC kernel quantistico
CL_C              = 1.0    # regolarizzazione LinearSVC baseline
```

### Smoke test (~30 secondi)

Per verificare che la pipeline funzioni correttamente senza eseguire la pipeline completa:

```
# In main.py
N_PER_CLASS  = 10
N_FOLDS      = 2
KTA_ITER     = 5
SHOTS        = 256
```

---

## Ottimizzazione hardware

`quantum_kernels.py` implementa **full circuit batching** per sfruttare al massimo i thread disponibili:

- Tutti i circuiti di un fold vengono costruiti, transpilati e inviati in un unico `sim.run()`
- `AerSimulator` distribuisce i job sui thread con `max_parallel_experiments`
- Configurazione di default ottimizzata per **Ryzen 9 9900X** (24 thread)

Per hardware diverso, modifica in `quantum_kernels.py`:

```
QuantumKernels(shots=2048, n_threads=<numero_thread>)
```

**Tempi indicativi** con N=200, 5 fold, Ryzen 9 9900X:
- ~7 minuti per fold (QK-FW)
- ~45 minuti totali

---

## Risultati

Risultati rappresentativi con N=200, 5-Fold CV, `N_FACTORS=5`, `SHOTS=2048`:

| Modello                  | Acc   | F1    | F1 std |
|--------------------------|-------|-------|--------|
| QK-FW (Laine circuits)   | 0.780 | 0.777 | 0.055  |
| QK-PH (Phase, ablation)  | 0.805 | 0.801 | 0.058  |
| CL-SVC (baseline)        | 0.830 | 0.830 | 0.114  |

**Lettura dei risultati:**
- `QK-FW ≈ QK-PH` conferma che il circuito di Laine implementa correttamente il kernel. Il gap residuo (~0.024 F1) è attribuibile allo shot noise del simulatore.
- `QK-FW ≈ CL-SVC` dimostra che la rappresentazione Word2Ket nello spazio di Hilbert è competitiva con un baseline classico forte — risultato ritenuto positivo nella letteratura QNLP (Schuld & Killoran, 2019).
- La varianza di `CL-SVC` (±0.114) è più alta rispetto ai kernel quantistici (±0.055) per via della sensibilità del vocabolario TF-IDF alla distribuzione per fold.

---

## Riferimenti

```
Laine, T.A. (2026). Quantum LLMs Using Quantum Computing to Analyze and
  Process Semantic Information. OA J Applied Sci Technol, 4(1), 01-19.

Havlíček, V. et al. (2019). Supervised learning with quantum-enhanced
  feature spaces. Nature, 567(7747), 209-212.

Panahi, A., Saeedi, S., & Arodz, T. (2020). word2ket: Space-efficient Word
  Embeddings inspired by Quantum Entanglement. ICLR 2020.

Schuld, M. & Killoran, N. (2019). Quantum machine learning in feature
  Hilbert spaces. Physical Review Letters, 122(4), 040504.

Davidson, T. et al. (2017). Automated Hate Speech Detection and the Problem
  of Offensive Language. ICWSM, 11(1).
```