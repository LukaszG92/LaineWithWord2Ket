"""
dataset.py
==========
Caricamento e preparazione del dataset Davidson et al. (2017).

Classi originali:
  0 = hate speech   → mappato a 1
  1 = offensive     → scartato
  2 = neither       → mappato a 0

Riferimento:
  Davidson et al. (2017), "Automated Hate Speech Detection and the Problem
  of Offensive Language", ICWSM.
"""

import re
import numpy as np
import pandas as pd


def clean_tweet(text: str) -> str:
    """
    Pulizia minima del testo raw dei tweet.

    Rimuove URL, anonimizza mention (@user), elimina il prefisso RT,
    decodifica HTML entities e normalizza spazi multipli.
    Le variazioni ortografiche deliberate (h@te, n1gga ecc.) vengono
    preservate perché sono segnale discriminante per i char n-grams.
    """
    text = re.sub(r'http\S+', '', text)                          # URL
    text = re.sub(r'@\w+', '@user', text)                        # mention → token neutro
    text = re.sub(r'^RT\s+', '', text, flags=re.MULTILINE)       # RT prefix
    text = re.sub(r'&amp;|&lt;|&gt;|&quot;|&#\d+;', ' ', text)  # HTML entities
    text = re.sub(r'\s+', ' ', text).strip()                     # spazi multipli
    return text


def load_hate_speech_dataset(
    csv_path: str = "labeled_data.csv",
    n_per_class: int = 100,
    random_state: int = 42,
) -> tuple[list[str], np.ndarray]:
    """
    Carica un campione bilanciato hate / non-hate dal CSV Davidson.

    Parametri
    ----------
    csv_path      : percorso al file labeled_data.csv
    n_per_class   : campioni per classe (default 100 → totale 200)
    random_state  : seed per riproducibilità

    Ritorna
    -------
    texts  : lista di stringhe pulite
    labels : array numpy int  (1 = hate, 0 = non-hate)
    """
    df = pd.read_csv(csv_path)

    hate_df  = df[df['class'] == 0].sample(n_per_class, random_state=random_state)
    clean_df = df[df['class'] == 2].sample(n_per_class, random_state=random_state)

    final_df = pd.concat([hate_df, clean_df]).sample(frac=1, random_state=random_state)

    texts  = [clean_tweet(t) for t in final_df['tweet'].tolist()]
    labels = np.array([1 if c == 0 else 0 for c in final_df['class']])

    return texts, labels


def load_dataset(csv_path: str = "labeled_data.csv",
                 n_per_class: int = 100,
                 random_state: int = 42):
    """Alias di load_hate_speech_dataset per compatibilità con main.py."""
    return load_hate_speech_dataset(csv_path, n_per_class, random_state)


def dataset_summary(texts: list, labels: np.ndarray):
    """Stampa un breve riepilogo del dataset caricato."""
    n_hate    = int(np.sum(labels == 1))
    n_nonhate = int(np.sum(labels == 0))
    print(f"  Campioni totali:     {len(labels)}")
    print(f"  Classe 1 (hate):     {n_hate}")
    print(f"  Classe 0 (non-hate): {n_nonhate}")
    print(f"\n  Esempi:")
    for cls, tag in [(1, "HATE"), (0, "NON-HATE")]:
        idxs = np.where(labels == cls)[0][:2]
        for i in idxs:
            txt = texts[i][:70] + "..." if len(texts[i]) > 70 else texts[i]
            print(f"    [{tag:>8}] \"{txt}\"")