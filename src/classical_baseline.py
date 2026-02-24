"""
classical_baseline.py
=====================
Baseline classico: TF-IDF character n-grams + LinearSVC.

LinearSVC è la scelta corretta come baseline per confronto con kernel SVM
quantistico perché:
  - È ottimizzato esplicitamente per testi sparsi ad alta dimensione
  - Usa la stessa famiglia di classificatori (SVM lineare) del QK-PH,
    rendendo il confronto "feature representation" più diretto
  - È molto più forte di cosine/RBF su TF-IDF di testi brevi
  - È computazionalmente efficiente: nessuna matrice kernel da calcolare

La pipeline è intenzionalmente semplice: TF-IDF fit su train, transform
su test, predict con LinearSVC. Nessun parametro condiviso con la pipeline
quantistica, nessun leakage possibile.

IMPORTANTE — uso corretto in cross-validation:
  Istanziare un nuovo ClassicalBaseline per ogni fold e chiamare
  fit() SOLO sui dati di training.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV


class ClassicalBaseline:

    def __init__(self, C: float = 1.0):
        """
        Parametri
        ----------
        C : parametro di regolarizzazione di LinearSVC (default 1.0)
        """
        self.C = C
        # LinearSVC wrappato in CalibratedClassifierCV per avere predict_proba
        # se necessario in futuro; per ora usiamo solo predict()
        self._pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                analyzer='char_wb',
                ngram_range=(3, 6),
                max_features=2000,
                sublinear_tf=True,
                min_df=2,
            )),
            ('svm', LinearSVC(
                C=C,
                class_weight='balanced',
                max_iter=2000,
                random_state=42,
            )),
        ])
        self._fitted = False

    # ──────────────────────────────────────────────────────────────────────────

    def fit(self, texts: list[str], y: np.ndarray) -> "ClassicalBaseline":
        """
        Fitta TF-IDF + LinearSVC sui dati di training.

        Da chiamare SOLO sui dati di training di ogni fold CV.
        """
        self._pipeline.fit(texts, y)
        self._fitted = True
        return self

    def predict(self, texts: list[str]) -> np.ndarray:
        """
        Predice le etichette per nuovi testi.

        Da chiamare sui dati di test di ogni fold CV.
        """
        if not self._fitted:
            raise RuntimeError(
                "ClassicalBaseline non fittato. Chiamare fit() prima."
            )
        return self._pipeline.predict(texts)
