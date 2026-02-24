"""
word2ket_encoder.py
===================
Encoder Word2Ket con ottimizzazione Kernel Target Alignment (KTA).

Dato un embedding denso x ∈ R^d, produce una lista di n_factors ket
|v_i⟩ ∈ C^2, uno per qubit, che formano uno stato prodotto tensoriale:

    |ψ(x)⟩ = |v_0(x)⟩ ⊗ |v_1(x)⟩ ⊗ ... ⊗ |v_{n-1}(x)⟩

La matrice di proiezione P ∈ R^{d × 2n} è ottimizzata via KTA
per massimizzare l'allineamento tra il kernel di fase risultante
e le etichette di classe (matrice target ideale).

Riferimenti:
  - Panahi et al. (2020), "word2ket", ICLR 2020
  - Laine (2026), OA J Applied Sci Technol, 4(1), 01-19
  - Cristianini et al. (2002), "On Kernel-Target Alignment", NeurIPS

IMPORTANTE — uso corretto in cross-validation:
  fit_kta() deve essere chiamato SOLO sugli embedding di training di
  ogni fold, mai sull'intero dataset. La matrice _projection apprende
  dalla struttura (X_train, y_train) e non deve mai vedere y_test.
"""

import numpy as np
from scipy.optimize import minimize


class Word2KetEncoder:

    def __init__(self, n_factors: int, complex_phase: bool = True):
        """
        Parametri
        ----------
        n_factors     : numero di fattori (qubit). L'embedding di input
                        deve avere dimensione 2^n_factors.
        complex_phase : se True, ottimizza anche le fasi complesse φ
                        (parametri aggiuntivi n_factors). Raccomandato.
        """
        self.n_factors    = n_factors
        self.embed_dim    = 2 ** n_factors
        self.complex_phase = complex_phase
        self._projection  = None  # R^{d × n_params}, fittata da fit_kta()

    # ──────────────────────────────────────────────────────────────────────────

    def fit_kta(
        self,
        embeddings: np.ndarray,
        y: np.ndarray,
        n_iter: int = 30,
        verbose: bool = True,
    ) -> "Word2KetEncoder":
        """
        Ottimizza la matrice di proiezione massimizzando il Kernel
        Target Alignment tra il kernel di fase approssimato e y.

        La funzione obiettivo usa un'approssimazione analitica del
        phase kernel (distanza angolare coseno) che correla fortemente
        con il phase kernel esatto, rendendo l'ottimizzazione veloce
        senza dover simulare circuiti quantistici.

        Parametri
        ----------
        embeddings : array (n_train, d) — SOLO dati di training del fold
        y          : array (n_train,) — etichette di training del fold
        n_iter     : massimo iterazioni L-BFGS-B
        verbose    : stampa progress

        Ritorna
        -------
        self (per method chaining)
        """
        d = embeddings.shape[1]
        n_params = self.n_factors * (2 if self.complex_phase else 1)

        # Matrice target ideale: T_ij = 1 se stessa classe, 0 altrimenti
        y_vec = np.array(y).reshape(-1, 1)
        T = (y_vec == y_vec.T).astype(float)
        T /= np.linalg.norm(T)  # normalizzazione di Frobenius

        if verbose:
            print(f"  -> KTA: ottimizzazione su {len(y)} campioni "
                  f"({n_iter} iterazioni max)...")

        def objective(P_flat):
            P      = P_flat.reshape(d, n_params)
            params = embeddings @ P
            theta  = np.tanh(params[:, :self.n_factors]) * np.pi

            # Kernel di fase approssimato: K_ij = media_f cos(θ_i^f - θ_j^f)
            K = np.zeros((len(y), len(y)))
            for f in range(self.n_factors):
                K += np.cos(theta[:, f:f + 1] - theta[:, f:f + 1].T)
            K = (K / self.n_factors + 1) / 2  # scala in [0, 1]

            K_norm    = K / (np.linalg.norm(K) + 1e-12)
            alignment = np.sum(K_norm * T)
            return -alignment  # minimizziamo il negativo

        # Inizializzazione Xavier
        limit     = np.sqrt(6.0 / (d + n_params))
        initial_P = np.random.uniform(-limit, limit, (d, n_params)).flatten()

        res = minimize(
            objective, initial_P,
            method='L-BFGS-B',
            options={'maxiter': n_iter, 'ftol': 1e-9},
        )

        self._projection = res.x.reshape(d, n_params)

        if verbose:
            print(f"  -> KTA completato. Alignment stimato: {-res.fun:.4f}")

        return self

    # ──────────────────────────────────────────────────────────────────────────

    def encode(self, embedding: np.ndarray) -> list[np.ndarray]:
        """
        Codifica un singolo embedding in una lista di n_factors ket.

        Ogni ket |v_i⟩ = [cos(θ_i/2), sin(θ_i/2)·e^{iφ_i}] ∈ C^2.

        Ritorna
        -------
        kets : lista di n_factors array complex128 di shape (2,)
        """
        if self._projection is None:
            raise RuntimeError(
                "Word2KetEncoder non fittato. Chiamare fit_kta() prima."
            )

        params = embedding @ self._projection

        thetas = np.clip(
            np.arccos(np.tanh(params[:self.n_factors])),
            0.1, np.pi - 0.1,
        )

        phis = (np.pi * np.tanh(params[self.n_factors:]) + np.pi
                if self.complex_phase
                else np.zeros(self.n_factors))

        kets = []
        for i in range(self.n_factors):
            ket = np.array([
                np.cos(thetas[i] / 2),
                np.sin(thetas[i] / 2) * np.exp(1j * phis[i]),
            ], dtype=np.complex128)
            kets.append(ket)

        return kets

    def encode_batch(self, embeddings: np.ndarray) -> list[list[np.ndarray]]:
        """
        Codifica un array di embedding.

        Ritorna
        -------
        lista di n_samples elementi, ciascuno una lista di n_factors ket
        """
        return [self.encode(emb) for emb in embeddings]
