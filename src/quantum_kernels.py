"""
quantum_kernels.py
==================
Kernel quantistici basati sui circuiti di Laine (2026).

Implementa il Factor-Wise Kernel (QK-FW), che usa direttamente il
circuito Hadamard di Laine (Eq. 35) per calcolare l'overlap parziale
Re(<v_i^a | v_i^b>) su ogni fattore Word2Ket separatamente.

Struttura del circuito (Laine Eq. 35, Fig. 3):
  Qubit 0: amplitude encoding delle componenti reali di ket_a
  Qubit 1: amplitude encoding delle componenti reali di ket_b
  Gate H su entrambi i qubit
  Misura → P(|0>) per estrarre Re(<v_i^a | v_i^b>)

Il kernel finale è il prodotto degli overlap parziali su tutti i fattori:
  K_FW(a, b) = ∏_{i=1}^{n} Re(<v_i^a | v_i^b>)

Ottimizzazione per Ryzen 9 9900X:
  - Full circuit batching: tutti i circuiti vengono costruiti prima
    e inviati in un unico sim.run()
  - transpile() sulla lista intera (parallelizzato da Qiskit internamente)
  - max_parallel_experiments=24: un thread per circuito nel batch

Supporta sia matrici Gram (train×train) sia matrici rettangolari
(test×train), necessarie per la cross-validation anti-leakage.

Basato su:
  - Laine (2026), OA J Applied Sci Technol, 4(1), 01-19  [Eq. 35, Fig. 3]
  - Havlíček et al. (2019), Nature 567, 209-212
  - Panahi et al. (2020), word2ket, ICLR 2020
"""

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator


class QuantumKernels:
    """
    Calcola il Factor-Wise Kernel di Laine con circuit batching ottimizzato.

    Parameters
    ----------
    shots : int
        Numero di misure per circuito. Default 2048.
    n_threads : int
        Numero di thread paralleli per AerSimulator. Default 24 (9900X).
    """

    def __init__(self, shots: int = 2048, n_threads: int = 24):
        self.shots = shots
        self.sim = AerSimulator()
        self.sim.set_options(
            max_parallel_threads=n_threads,
            max_parallel_experiments=n_threads,  # un thread per circuito nel batch
            max_parallel_shots=1,                 # non splittare shots di un singolo circuito
        )

    # ─────────────────────────────────────────────────────────────────────────
    # CIRCUIT BUILDER  (costruzione pura, nessuna esecuzione)
    # ─────────────────────────────────────────────────────────────────────────

    def _build_fw_circuit(self, ket_a: np.ndarray, ket_b: np.ndarray) -> QuantumCircuit:
        """
        Costruisce il circuito Hadamard di Laine (Eq. 35) per un singolo fattore.

        Amplitude encoding delle parti reali di ket_a e ket_b su 2 qubit,
        gate H, misura → P(|0>) da cui si estrae Re(<v_a|v_b>).

        Parameters
        ----------
        ket_a, ket_b : np.ndarray
            Ket di singolo qubit (array complesso di dimensione 2).
            Solo la parte reale viene usata per il circuito FW.

        Returns
        -------
        QuantumCircuit (2 qubit, 2 bit classici)
        """
        va, vb = np.real(ket_a), np.real(ket_b)
        qc = QuantumCircuit(2, 2)
        for k in range(2):
            s = np.array([va[k], vb[k]], dtype=np.complex128)
            norm = np.linalg.norm(s)
            if norm > 1e-12:
                qc.initialize(s / norm, k)
        qc.h([0, 1])
        qc.measure([0, 1], [0, 1])
        return qc

    # ─────────────────────────────────────────────────────────────────────────
    # OVERLAP EXTRACTION  (counts → valore scalare)
    # ─────────────────────────────────────────────────────────────────────────

    def _fw_overlap_from_counts(self, counts: dict,
                                 ket_a: np.ndarray,
                                 ket_b: np.ndarray) -> float:
        """
        Ricostruisce Re(<v_a|v_b>) dai counts del circuito Hadamard.

        Formula (Laine Eq. 35):
          Re(<v_a|v_b>) = (1/2) * Σ_k c_k^2 * (2*P(|0>_k) - 1)
          dove c_k = ||[va[k], vb[k]]||

        Parameters
        ----------
        counts : dict
            Dizionario bitstring → conteggio da AerSimulator.
        ket_a, ket_b : np.ndarray
            Stessi ket usati per costruire il circuito.

        Returns
        -------
        float
            Valore in [-1, 1].
        """
        va, vb = np.real(ket_a), np.real(ket_b)
        overlap = 0.0
        for k in range(2):
            p0 = sum(c for bs, c in counts.items()
                     if bs[-(k + 1)] == '0') / self.shots
            c2 = va[k] ** 2 + vb[k] ** 2
            overlap += 0.5 * c2 * (2 * p0 - 1)
        return overlap

    # ─────────────────────────────────────────────────────────────────────────
    # KERNEL MATRIX  (Gram e rettangolare)
    # ─────────────────────────────────────────────────────────────────────────

    def compute_fw(self, kets_a: list, kets_b: list = None,
                   label: str = "QK-FW") -> np.ndarray:
        """
        Calcola la matrice kernel Factor-Wise con full circuit batching.

        Modalità:
          - Gram matrix (kets_b=None): K[i,j] per i,j in kets_a.
            Sfrutta simmetria K[i,j]=K[j,i], calcola solo triangolo superiore.
          - Rettangolare (kets_b fornito): K[i,j] per i in kets_a, j in kets_b.
            Usata per K_te = kernel(test_kets, train_kets) nella CV.

        Flusso:
          1. Costruisce tutti i circuiti (n_pairs × n_factors)
          2. transpile() sulla lista intera → parallelizzato da Qiskit
          3. Un unico sim.run() → Aer distribuisce sui thread
          4. Riassembla la matrice dai counts

        Parameters
        ----------
        kets_a : list[list[np.ndarray]]
            Lista di N_a stati Word2Ket.
        kets_b : list[list[np.ndarray]], optional
            Lista di N_b stati. Se None, Gram matrix di kets_a.
        label : str
            Etichetta per i messaggi di progresso.

        Returns
        -------
        K : np.ndarray, shape (N_a, N_b)
        """
        gram = (kets_b is None)
        if gram:
            kets_b = kets_a

        n_a      = len(kets_a)
        n_b      = len(kets_b)
        n_factors = len(kets_a[0])

        # ── 1. Costruzione circuiti ──────────────────────────────────────────
        pairs        = []
        raw_circuits = []

        print(f"  [{label}] Costruzione circuiti...", end='\r')

        if gram:
            # Solo triangolo superiore (i <= j)
            for i in range(n_a):
                for j in range(i, n_a):
                    for f in range(n_factors):
                        raw_circuits.append(
                            self._build_fw_circuit(kets_a[i][f], kets_b[j][f])
                        )
                    pairs.append((i, j))
        else:
            # Tutte le coppie (i, j)
            for i in range(n_a):
                for j in range(n_b):
                    for f in range(n_factors):
                        raw_circuits.append(
                            self._build_fw_circuit(kets_a[i][f], kets_b[j][f])
                        )
                    pairs.append((i, j))

        total = len(raw_circuits)
        n_pairs = len(pairs)

        # ── 2. Transpile ─────────────────────────────────────────────────────
        print(f"  [{label}] Transpile di {total} circuiti...      ", end='\r')
        transpiled = transpile(raw_circuits, self.sim, optimization_level=0)

        # ── 3. Esecuzione batch ───────────────────────────────────────────────
        print(f"  [{label}] Esecuzione batch ({total} circuiti)...", end='\r')
        all_counts = self.sim.run(transpiled, shots=self.shots).result().get_counts()

        # get_counts() → list se multipli circuiti, dict se uno solo
        if isinstance(all_counts, dict):
            all_counts = [all_counts]

        # ── 4. Riassembla matrice ─────────────────────────────────────────────
        K       = np.zeros((n_a, n_b))
        circ_idx = 0

        for (i, j) in pairs:
            factor_overlaps = []
            for f in range(n_factors):
                ov = self._fw_overlap_from_counts(
                    all_counts[circ_idx], kets_a[i][f], kets_b[j][f]
                )
                factor_overlaps.append(ov)
                circ_idx += 1

            val = float(np.prod(factor_overlaps))
            K[i, j] = val
            if gram and i != j:
                K[j, i] = val   # sfrutta simmetria

        print(f"  [{label}]: {n_pairs}/{n_pairs} completato" + " " * 30)
        return K
