"""
phase_kernel.py
===============
Phase kernel quantistico — implementazione puramente classica.

Il phase kernel misura la fedeltà tra due stati prodotto tensoriali:

    K(ψ_a, ψ_b) = |⟨ψ_a|ψ_b⟩|²
                = |∏_i ⟨v_i^a|v_i^b⟩|²

dove |ψ⟩ = ⊗_i |v_i⟩ è la codifica Word2Ket.

Perché non serve Qiskit:
  Il phase kernel è il modulo quadro del prodotto interno analitico tra
  due stati quantistici. Non richiede simulazione di circuiti — è
  calcolabile esattamente in forma chiusa. Corrisponde al "fidelity kernel"
  di Havlicek et al. (2019) per stati puri.

Riferimenti:
  - Havlicek et al. (2019), Nature 567, 209-212
  - Schuld & Killoran (2019), PRL 122, 040504
"""

import numpy as np


def phase_kernel_single(
    kets_a: list[np.ndarray],
    kets_b: list[np.ndarray],
) -> float:
    """
    Phase kernel tra due stati Word2Ket.

    Parametri
    ----------
    kets_a, kets_b : liste di n_factors ket (array complex128 di shape (2,))

    Ritorna
    -------
    K ∈ [0, 1]
    """
    product = 1.0 + 0j
    for ka, kb in zip(kets_a, kets_b):
        product *= np.dot(np.conj(ka), kb)
    return float(np.abs(product) ** 2)


def phase_kernel_matrix(
    kets_a: list,
    kets_b: list = None,
) -> np.ndarray:
    """
    Matrice kernel phase tra due insiemi di stati Word2Ket.

    Se kets_a è kets_b (stesso oggetto), sfrutta la simmetria
    K(a,b) = K(b,a) calcolando solo il triangolo superiore.

    Parametri
    ----------
    kets_a : lista di n_a stati (ciascuno è lista di n_factors ket)
    kets_b : lista di n_b stati

    Ritorna
    -------
    K : array float64 (n_a, n_b)
    """
    if kets_b is None:
        kets_b = kets_a
    n_a   = len(kets_a)
    n_b   = len(kets_b)
    same  = kets_a is kets_b
    K     = np.zeros((n_a, n_b))

    for i in range(n_a):
        j_start = i if same else 0
        for j in range(j_start, n_b):
            val = phase_kernel_single(kets_a[i], kets_b[j])
            K[i, j] = val
            if same and i != j:
                K[j, i] = val

    return K


def kernel_stats(K: np.ndarray, labels: np.ndarray = None) -> dict:
    """
    Calcola statistiche descrittive sulla matrice kernel.

    Parameters
    ----------
    K      : np.ndarray, shape (N, N)
    labels : np.ndarray, shape (N,), optional
        Se fornite, calcola separabilità intra/inter-classe.

    Returns
    -------
    dict con chiavi: mean, std, min, max
    e opzionalmente: intra_0, intra_1, inter, gap
    """
    mask = ~np.eye(K.shape[0], dtype=bool)
    off  = K[mask]

    stats = {
        'mean': float(np.mean(off)),
        'std':  float(np.std(off)),
        'min':  float(np.min(off)),
        'max':  float(np.max(off)),
    }

    if labels is not None:
        m00 = np.outer(labels == 0, labels == 0) & mask
        m11 = np.outer(labels == 1, labels == 1) & mask
        m01 = np.outer(labels == 0, labels == 1)

        i0    = float(np.mean(K[m00])) if m00.any() else 0.0
        i1    = float(np.mean(K[m11])) if m11.any() else 0.0
        inter = float(np.mean(K[m01])) if m01.any() else 0.0
        gap   = (i0 + i1) / 2 - inter

        stats.update({
            'intra_0': i0,
            'intra_1': i1,
            'inter':   inter,
            'gap':     gap,
        })

    return stats