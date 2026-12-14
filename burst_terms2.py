"""Détection automatique de termes en burst (Kleinberg 2002), sans liste de termes.

Usage : python burst_terms.py corpus_test.txt [--min-docs 15] [--gamma 1.0] [--top 15]
                              [--bigrams] [--out burst_results.csv] [--plot]
Format d'entrée : une ligne par document, 'annee###texte'.
"""
import argparse
import csv
import re
from collections import defaultdict

import numpy as np
from scipy.special import gammaln

STOP = set("a an the of and or in on for to with by from is are was were be been this that "
           "we our it its as at which these those using based can also not but than into "
           "such their has have had more most other over under between automatic automatique book traduction".split())


# ---------- 1. Lecture et tokenisation ----------
def tokenize(text):
    """Mots simples ou multitermes déjà joints par '_' (ex. 'topic_model' reste un seul terme)."""
    words = re.findall(r"[a-z]+(?:_[a-z]+)*", text.lower())
    return [w for w in words if len(w) > 2 and w not in STOP]


def add_bigrams(tokens):
    """Ajoute les bigrammes de mots simples consécutifs (après retrait des mots vides).
    Les multitermes déjà présents dans les données (contenant '_') ne sont pas recombinés."""
    return tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])
                     if "_" not in a and "_" not in b]


def load_corpus(path, bigrams=False):
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "###" not in line:
                continue
            year, text = line.rstrip("\n").split("###", 1)
            toks = tokenize(text)
            if bigrams:
                toks = add_bigrams(toks)
            docs.append((int(year), set(toks)))  # set => fréquence documentaire
    return docs


# ---------- 2. Séries temporelles par terme ----------
def build_series(docs, min_docs):
    years = sorted({y for y, _ in docs})
    idx = {y: i for i, y in enumerate(years)}
    d = np.zeros(len(years))
    counts = defaultdict(lambda: np.zeros(len(years)))
    for y, terms in docs:
        d[idx[y]] += 1
        for t in terms:
            counts[t][idx[y]] += 1
    counts = {t: r for t, r in counts.items() if r.sum() >= min_docs}
    return years, d, counts


# ---------- 3. Algorithme de Kleinberg (automate à k états, Viterbi) ----------
def kleinberg(r, d, s=2.0, gamma=1.0, k=3):
    n = len(r)
    p = np.minimum((r.sum() / d.sum()) * s ** np.arange(k), 0.9999)
    lc = gammaln(d + 1) - gammaln(r + 1) - gammaln(d - r + 1)
    # cost[t, i] = -log vraisemblance binomiale de la période t dans l'état i
    cost = -(lc[:, None] + r[:, None] * np.log(p) + (d - r)[:, None] * np.log(1 - p))
    tau = gamma * np.log(n)
    up = lambda i, j: (j - i) * tau if j > i else 0.0

    C = np.full((n, k), np.inf)
    back = np.zeros((n, k), int)
    C[0] = [up(0, j) + cost[0, j] for j in range(k)]
    for t in range(1, n):
        for j in range(k):
            c = [C[t - 1, i] + up(i, j) for i in range(k)]
            back[t, j] = int(np.argmin(c))
            C[t, j] = min(c) + cost[t, j]

    st = [int(np.argmin(C[-1]))]
    for t in range(n - 1, 0, -1):
        st.append(back[t, st[-1]])
    st = st[::-1]

    weights = np.array([max(0.0, cost[t, 0] - cost[t, s_]) if s_ > 0 else 0.0
                        for t, s_ in enumerate(st)])
    return st, weights


def extract_bursts(states, weights, years):
    """Regroupe les périodes consécutives en état > 0 en intervalles."""
    out, start = [], None
    for i, s_ in enumerate(states + [0]):
        if s_ > 0 and start is None:
            start = i
        elif s_ == 0 and start is not None:
            out.append((years[start], years[i - 1], float(weights[start:i].sum())))
            start = None
    return out


# ---------- 4. Export CSV ----------
def export_csv(results, counts, path):
    """Une ligne par burst : terme, type, score total, début, fin, poids du burst, nb de documents."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["term", "type", "total_score", "burst_start", "burst_end",
                    "burst_weight", "n_docs"])
        for term, score, bursts in results:
            n = term.count("_") + 1
            kind = {1: "unigram", 2: "bigram"}.get(n, f"{n}-gram")
            for b0, b1, wt in bursts:
                w.writerow([term, kind, round(score, 2), b0, b1, round(wt, 2),
                            int(counts[term].sum())])


# ---------- 5. Programme principal ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--min-docs", type=int, default=15)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--bigrams", action="store_true", help="inclure les bigrammes")
    ap.add_argument("--out", default="burst_results.csv", help="fichier CSV de sortie")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--plot-n", type=int, default=4, help="nombre de termes tracés")
    a = ap.parse_args()

    docs = load_corpus(a.path, a.bigrams)
    years, d, counts = build_series(docs, a.min_docs)
    print(f"{len(docs)} documents, {len(years)} périodes, {len(counts)} termes analysés\n")

    results = []
    for term, r in counts.items():
        states, w = kleinberg(r, d, gamma=a.gamma)
        bursts = extract_bursts(states, w, years)
        if bursts:
            results.append((term, w.sum(), bursts))
    results.sort(key=lambda x: x[1], reverse=True)

    export_csv(results, counts, a.out)
    print(f"{len(results)} termes en burst, exportés dans {a.out}\n")

    print(f"{'terme':<20}{'score':>8}  bursts (début-fin, poids)")
    for term, score, bursts in results[:a.top]:
        txt = "; ".join(f"{b0}-{b1} ({w:.1f})" for b0, b1, w in bursts)
        print(f"{term:<20}{score:>8.1f}  {txt}")

    if a.plot and results:
        import matplotlib.pyplot as plt
        top = results[:a.plot_n]
        #top = results[:10]
        fig, axes = plt.subplots(len(top) + 1, 1, figsize=(8, 2.2 * len(top) + 1.8),
                                 sharex=True,
                                 gridspec_kw={"height_ratios": [1] * len(top) + [0.8]})
        for ax, (term, score, bursts) in zip(axes[:-1], top):
            ax.plot(years, counts[term] / d, marker="o", ms=3)
            for b0, b1, _ in bursts:
                ax.axvspan(b0 - .5, b1 + .5, color="orange", alpha=.3)
            ax.set_ylabel(term)
        # Dernier panneau : nombre total de documents par année (d_t), échelle log
        axd = axes[-1]
        axd.bar(years, d, color="gray", width=0.8)
        axd.set_yscale("log")
        axd.set_ylabel("documents\npar an (d_t)")
        axd.set_xlabel("année")
        from matplotlib.ticker import MaxNLocator
        axd.xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.tight_layout()
        plt.savefig("bursts.png", dpi=120)
        print("\nGraphique : bursts.png")


if __name__ == "__main__":
    main()
