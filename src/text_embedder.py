"""
text_embedder.py
================
Pipeline di embedding testo → vettore denso.

TF-IDF character n-grams (3,6) + TruncatedSVD + L2-normalization.

Motivazione della scelta:
  - char_wb n-grams (3,6): catturano pattern sub-lessicali tipici del
    linguaggio offensivo (slur, variazioni ortografiche deliberate usate
    per eludere filtri, terminologia gergale).
  - TruncatedSVD: riduce la dimensionalità a 2^n_factors per compatibilità
    con la decomposizione tensoriale Word2Ket.
  - L2-normalization: allinea le norme con il formato atteso dall'encoder
    Word2Ket e rende il cosine similarity equivalente al prodotto scalare.

IMPORTANTE — uso corretto in cross-validation:
  Chiamare fit_transform() SOLO sui dati di training di ogni fold.
  Chiamare transform() sui dati di test. Non fittare mai su tutto il dataset.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import normalize


class TextEmbedder:

    def __init__(self, target_dim: int = 32):
        """
        Parametri
        ----------
        target_dim : dimensione dell'embedding di output.
                     Deve essere una potenza di 2 (es. 16, 32, 64)
                     per compatibilità con Word2Ket.
        """
        self.target_dim = target_dim
        self._pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                analyzer='char_wb',   # character n-grams within word boundaries
                ngram_range=(3, 6),   # da trigrammi a 6-grammi
                max_features=2000,    # cap del vocabolario
                sublinear_tf=True,    # log-normalization dei TF
                min_df=2,             # ignora termini rarissimi
            )),
            ('svd', TruncatedSVD(
                n_components=target_dim,
                random_state=42,
            )),
        ])
        self._fitted = False

    # ──────────────────────────────────────────────────────────────────────────

    def fit_transform(self, texts: list[str]) -> tuple[np.ndarray, dict]:
        """
        Fitta la pipeline sui testi forniti e ne restituisce l'embedding.

        Da chiamare SOLO sui dati di training di ogni fold CV.

        Ritorna
        -------
        X    : array (n_samples, target_dim), L2-normalizzato
        info : dict con statistiche della pipeline (per logging)
        """
        X = self._pipeline.fit_transform(texts)
        X = normalize(X)
        self._fitted = True

        tfidf = self._pipeline.named_steps['tfidf']
        svd   = self._pipeline.named_steps['svd']

        return X, {
            'vocab_size':        len(tfidf.vocabulary_),
            'svd_components':    svd.n_components,
            'variance_explained': svd.explained_variance_ratio_.sum(),
        }

    def transform(self, texts: list[str]) -> np.ndarray:
        """
        Trasforma nuovi testi usando la pipeline già fittata.

        Da chiamare sui dati di test di ogni fold CV.

        Ritorna
        -------
        X : array (n_samples, target_dim), L2-normalizzato
        """
        if not self._fitted:
            raise RuntimeError(
                "TextEmbedder non ancora fittato. "
                "Chiamare fit_transform() prima di transform()."
            )
        X = self._pipeline.transform(texts)
        return normalize(X)
