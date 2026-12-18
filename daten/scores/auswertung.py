#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Auswertung der Rosetta/AlphaFold-Scores der C5aR1-Peptidbinder.

Liest die konkatenierte Score-Datei der Design-Pipeline, berechnet die in
Kapitel 5 berichteten Kennzahlen samt Signifikanztests und erzeugt die
Abbildungen 5.1 bis 5.5 sowie die Kandidatentabellen.

Die Abbildungen werden über das PGF-Backend mit pdflatex gesetzt und nutzen
dieselbe Schrift (mathpazo/Palatino) und dieselbe Textbreite wie die Arbeit,
damit Schriftbild und Schriftgrad mit dem Fließtext übereinstimmen.

Aufruf (aus dem Projektwurzelverzeichnis):
    python3 daten/scores/auswertung.py

Nils Scheland, BeLL 2026/2027
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402

# ── Typografie: identisch zur schriftlichen Arbeit ───────────────────────────
TEXTBREITE_PT = 398.3386          # \the\textwidth der Arbeit
TEXTBREITE_IN = TEXTBREITE_PT / 72.27

matplotlib.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "pgf.rcfonts": False,
    "pgf.preamble": "\n".join([
        r"\usepackage[T1]{fontenc}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage{mathpazo}",
    ]),
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 300,
})

# Farben: unterschiedliche Helligkeit, damit die Abbildungen auch im
# Graustufendruck unterscheidbar bleiben.
FARBE = {"N-Term": "#2F5C8A", "C-Term": "#C2601C"}
BESCHRIFTUNG = {"N-Term": "N-terminal", "C-Term": "C-terminal"}

# Aufbau der Designnamen, am Beispiel
#   625_7Y64_C-Term_lin3_1_T0.1_5_0005
# idx       fortlaufende Nummer der Sequenz (1 bis 1500)
# ziel      Zielstruktur
# terminus  Verankerung des entworfenen Abschnitts
# lin       Zahl der an den konservierten Kern angefügten Reste
# rueckgrat Nummer des RFdiffusion-Rückgrats innerhalb dieser Länge (0 bis 9)
# temp      Sampling-Temperatur des Sequenzdesigns
# sequenz   Nummer der von LigandMPNN erzeugten Sequenz (1 bis 5)
# ausgabe   Nummer der Rosetta-Ausgabe zu dieser Sequenz (1 bis 10)
NAMENSMUSTER = re.compile(
    r"^(?P<idx>\d+)_(?P<ziel>\w+)_(?P<terminus>N-Term|C-Term)"
    r"_lin(?P<lin>\d+)_(?P<rueckgrat>\d+)_T(?P<temp>[\d.]+)"
    r"_(?P<sequenz>\d+)_(?P<ausgabe>\d+)$"
)

# Filterkriterien des de-novo-Binder-Designs
SCHWELLE_PLDDT = 80.0
SCHWELLE_PAE = 10.0

# Unveränderter Kern jedes Entwurfs: das C-terminale Oktapeptid von C5a. Die
# Peptidlänge ergibt sich als len(KERN) + Zahl der angefügten Reste (Feld 'lin').
KERN = "HKDMQLGR"


def komma(x, _pos=None) -> str:
    """Achsenbeschriftung mit deutschem Dezimalkomma und echtem Minuszeichen.

    Das Minuszeichen wird als Mathematik-Minus gesetzt, damit es nicht als
    kurzer Bindestrich erscheint.
    """
    s = f"{x:g}".replace(".", ",")
    if s.startswith("-"):
        s = r"$-$" + s[1:]
    return s


def komma_fest(x: float, stellen: int) -> str:
    """Tabellenwert mit fester Zahl an Nachkommastellen.

    Anders als :func:`komma` behält diese Form nachlaufende Nullen bei, damit
    die Spalten einer Tabelle einheitlich ausgerichtet bleiben.
    """
    s = f"{x:.{stellen}f}".replace(".", ",")
    if s.startswith("-"):
        s = r"$-$" + s[1:]
    return s


def lade_scores(pfad: Path) -> dict[str, np.ndarray]:
    """Liest eine Rosetta-Score-Datei und ergänzt die Felder des Designnamens.

    Zeilen ohne vollständigen AlphaFold-Spaltensatz werden verworfen; sie
    stammen aus Läufen, die nicht nachgefaltet wurden.
    """
    zeilen = pfad.read_text().splitlines()
    kopf = zeilen[1].split()[1:]
    daten: list[list[str]] = []
    unvollstaendig = 0
    for zeile in zeilen[2:]:
        felder = zeile.split()
        if not felder:
            continue
        if len(felder) != len(kopf) + 1:
            unvollstaendig += 1
            continue
        daten.append(felder[1:])
    if unvollstaendig:
        print(f"  Hinweis: {unvollstaendig} Zeilen ohne vollständige "
              f"AlphaFold-Spalten übersprungen.")

    spalten: dict[str, np.ndarray] = {}
    roh = list(zip(*daten))
    for name, werte in zip(kopf, roh):
        if name == "description":
            spalten[name] = np.array(werte)
        else:
            spalten[name] = np.asarray(werte, dtype=float)

    treffer = [NAMENSMUSTER.match(d) for d in spalten["description"]]
    if not all(treffer):
        fehlend = [d for d, t in zip(spalten["description"], treffer) if not t]
        raise ValueError(f"Designnamen nicht interpretierbar: {fehlend[:3]}")
    spalten["terminus"] = np.array([t["terminus"] for t in treffer])
    spalten["lin"] = np.array([int(t["lin"]) for t in treffer])
    spalten["temp"] = np.array([float(t["temp"]) for t in treffer])
    spalten["rueckgrat"] = np.array([int(t["rueckgrat"]) for t in treffer])
    spalten["sequenz"] = np.array([int(t["sequenz"]) for t in treffer])
    spalten["ausgabe"] = np.array([int(t["ausgabe"]) for t in treffer])
    spalten["ziel"] = np.array([t["ziel"] for t in treffer])

    # Kennungen der beiden übergeordneten Ebenen des Laufs. Sie werden für die
    # Robustheitsprüfung gebraucht: Je zehn Entwürfe gehen auf dieselbe Sequenz
    # und je 150 auf dasselbe Rückgrat zurück.
    spalten["id_sequenz"] = np.array([
        f"{t['terminus']}_{t['lin']}_{t['rueckgrat']}_{t['temp']}_{t['sequenz']}"
        for t in treffer])
    spalten["id_rueckgrat"] = np.array([
        f"{t['terminus']}_{t['lin']}_{t['rueckgrat']}" for t in treffer])
    return spalten


def beschreibe(werte: np.ndarray) -> str:
    q1, med, q3 = np.percentile(werte, [25, 50, 75])
    return (f"Median {med:7.3f}  IQR [{q1:7.3f}; {q3:7.3f}]  "
            f"Min {werte.min():7.3f}  Max {werte.max():7.3f}")


def rang_biserial(a: np.ndarray, b: np.ndarray, u: float) -> float:
    """Rangbiseriale Korrelation als Effektstärke zum Mann-Whitney-U-Test."""
    return 1.0 - 2.0 * u / (len(a) * len(b))


def pareto_front(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Indizes der Pareto-optimalen Punkte (beide Größen zu minimieren)."""
    ordnung = np.lexsort((y, x))
    front, bestes_y = [], np.inf
    for i in ordnung:
        if y[i] < bestes_y:
            front.append(i)
            bestes_y = y[i]
    return np.array(front)


# ── Statistik ───────────────────────────────────────────────────────────────

def statistik(d: dict[str, np.ndarray]) -> dict:
    ergebnis: dict = {}
    n_ges = len(d["description"])
    print(f"\nDesigns gesamt: {n_ges}   Zielstruktur: {set(d['ziel'])}")

    masken = {t: d["terminus"] == t for t in ("N-Term", "C-Term")}
    for t, m in masken.items():
        print(f"  {BESCHRIFTUNG[t]:13s}: n = {m.sum():5d}   "
              f"Verlängerungen {sorted(set(d['lin'][m]))}   "
              f"Temperaturen {sorted(set(d['temp'][m]))}")

    print("\n── Wirkung der Filterkriterien ──────────────────────────────")
    plddt, pae = d["plddt_binder"], d["pae_interaction"]
    f_plddt = plddt > SCHWELLE_PLDDT
    f_pae = pae < SCHWELLE_PAE
    print(f"  plddt_binder      : {beschreibe(plddt)}")
    print(f"    > {SCHWELLE_PLDDT:.0f}: {f_plddt.sum():5d} von {n_ges} "
          f"({100 * f_plddt.mean():.2f} %)")
    print(f"  pae_interaction   : {beschreibe(pae)}")
    print(f"    < {SCHWELLE_PAE:.0f}: {f_pae.sum():5d} von {n_ges} "
          f"({100 * f_pae.mean():.2f} %)")
    beide = f_plddt & f_pae
    print(f"  beide Kriterien   : {beide.sum():5d} von {n_ges} "
          f"({100 * beide.mean():.2f} %)")
    for spalte in ("packstat", "sc_value"):
        if np.ptp(d[spalte]) == 0:
            print(f"  {spalte:18s}: konstant {d[spalte][0]:.3f} "
                  f"— im Lauf nicht berechnet, als Kriterium unbrauchbar")
    ergebnis["filter"] = dict(n=n_ges, plddt=f_plddt.sum(), pae=f_pae.sum(),
                              beide=int(beide.sum()))

    print("\n── Vergleich der Verankerung (Mann-Whitney-U, zweiseitig) ───")
    for spalte, richtung in (("pae_interaction", "kleiner ist besser"),
                             ("dG_separated/dSASAx100", "negativer ist besser"),
                             ("dSASA_int", "größer ist besser"),
                             ("plddt_binder", "größer ist besser")):
        a = d[spalte][masken["N-Term"]]
        b = d[spalte][masken["C-Term"]]
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        r = rang_biserial(a, b, u)
        print(f"  {spalte:24s} ({richtung})")
        print(f"    N-terminal: {beschreibe(a)}")
        print(f"    C-terminal: {beschreibe(b)}")
        print(f"    U = {u:.4g}   p = {p:.3g}   rangbiserial r = {r:+.3f}")
        ergebnis.setdefault("vergleich", {})[spalte] = dict(
            u=float(u), p=float(p), r=float(r),
            med_n=float(np.median(a)), med_c=float(np.median(b)))

    print("\n── Einfluss der Sampling-Temperatur ────────────────────────")
    for t, m in masken.items():
        gruppen = [d["pae_interaction"][m & (d["temp"] == T)]
                   for T in sorted(set(d["temp"][m]))]
        h, p = stats.kruskal(*gruppen)
        spanne = max(np.median(g) for g in gruppen) - min(np.median(g) for g in gruppen)
        print(f"  {BESCHRIFTUNG[t]:13s}: Kruskal-Wallis H = {h:.2f}, p = {p:.3g}; "
              f"Spannweite der Mediane = {spanne:.3f}")
        ergebnis.setdefault("temperatur", {})[t] = dict(
            h=float(h), p=float(p), spanne=float(spanne))

    print("\n── Einfluss der Verlängerungslänge ─────────────────────────")
    for t, m in masken.items():
        laengen = sorted(set(d["lin"][m]))
        gruppen = [d["pae_interaction"][m & (d["lin"] == L)] for L in laengen]
        h, p = stats.kruskal(*gruppen)
        rho, p_rho = stats.spearmanr(d["lin"][m], d["pae_interaction"][m])
        mediane = {L: float(np.median(g)) for L, g in zip(laengen, gruppen)}
        bestes = min(mediane, key=mediane.get)
        print(f"  {BESCHRIFTUNG[t]:13s}: H = {h:.1f}, p = {p:.3g}; "
              f"Spearman rho = {rho:+.3f} (p = {p_rho:.3g}); "
              f"bestes lin = {bestes} (Median {mediane[bestes]:.2f})")
        print("    Mediane: " + "  ".join(f"lin{L}: {v:.2f}"
                                          for L, v in mediane.items()))
        ergebnis.setdefault("laenge", {})[t] = dict(
            h=float(h), p=float(p), rho=float(rho), bestes=int(bestes),
            mediane=mediane)
    return ergebnis


def grenzflaechen_guete(d: dict[str, np.ndarray]) -> None:
    """Vergleicht die Beschaffenheit der Grenzflächen beider Ansätze.

    Da packstat und sc_value im vorliegenden Lauf nicht berechnet wurden, treten
    an ihre Stelle die Wasserstoffbrücken über die Grenzfläche, die vergraben
    gebliebenen unabgesättigten Partner und die Zahl der beteiligten Reste.
    Alle flächenabhängigen Größen werden zusätzlich auf die vergrabene Fläche
    und auf die Zahl der Grenzflächenreste normiert, damit der Vergleich nicht
    allein die unterschiedliche Größe der Grenzflächen abbildet.
    """
    print("\n── Beschaffenheit der Grenzflächen ─────────────────────────")
    ist_n = d["terminus"] == "N-Term"

    flaeche = d["dSASA_int"]
    abgeleitet = {
        "nres_int": d["nres_int"],
        "hbonds_int": d["hbonds_int"],
        "delta_unsatHbonds": d["delta_unsatHbonds"],
        "H-Brücken je 1000 Å²": d["hbonds_int"] / flaeche * 1000,
        "unabgesättigt je 1000 Å²": d["delta_unsatHbonds"] / flaeche * 1000,
        "unabgesättigt je Rest": d["delta_unsatHbonds"] / d["nres_int"],
        "hydrophober Flächenanteil": d["dSASA_hphobic"] / flaeche,
    }

    for name, werte in abgeleitet.items():
        a, b = werte[ist_n], werte[~ist_n]
        u, p = stats.mannwhitneyu(a, b)
        r = rang_biserial(a, b, u)
        print(f"  {name:28s} N {np.median(a):8.3f}  C {np.median(b):8.3f}"
              f"   r = {r:+.3f}   p = {p:.2e}")


def laengenkontrolle(d: dict[str, np.ndarray]) -> dict:
    """Vergleicht die Verankerungen bei gleicher Peptidlänge.

    Die beiden Ansätze decken unterschiedliche Längenbereiche ab (C-terminal
    9 bis 12, N-terminal 11 bis 16 Reste). Der Vorsprung der C-terminalen
    Verankerung könnte daher ein Längenartefakt sein. Bei 11 und 12 Resten
    überlappen die Bereiche, sodass sich beide Ansätze dort bei identischer
    Länge gegenüberstellen lassen.
    """
    print("\n── Längenkontrollierter Vergleich (Interface-PAE) ──────────")
    laenge = len(KERN) + d["lin"]
    ergebnis: dict = {}
    for lg in sorted(set(laenge)):
        a = d["pae_interaction"][(d["terminus"] == "N-Term") & (laenge == lg)]
        b = d["pae_interaction"][(d["terminus"] == "C-Term") & (laenge == lg)]
        if not len(a) or not len(b):
            continue
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        r = rang_biserial(a, b, u)
        print(f"  {lg:2d} Reste: n = {len(a)}/{len(b)}   "
              f"Median N {np.median(a):.3f}  C {np.median(b):.3f}   "
              f"r = {r:+.3f}   p = {p:.3g}")
        ergebnis[int(lg)] = dict(n_n=len(a), n_c=len(b), r=float(r), p=float(p),
                                 med_n=float(np.median(a)), med_c=float(np.median(b)))
    if not ergebnis:
        print("  keine überlappenden Längen im Datensatz")
    return ergebnis


def robustheit_staffelung(d: dict[str, np.ndarray]) -> dict:
    """Prüft den Vergleich der Verankerungen gegen die Staffelung des Laufs.

    Die 15 000 Entwürfe sind keine 15 000 unabhängigen Beobachtungen: Je zehn
    von ihnen gehen auf dieselbe LigandMPNN-Sequenz und je 150 auf dasselbe
    RFdiffusion-Rückgrat zurück. Der Mann-Whitney-U-Test setzt Unabhängigkeit
    voraus; auf den Einzelentwürfen gerechnet, fällt sein p-Wert daher zu klein
    aus. Die Funktion wiederholt den Test deshalb auf den Medianen der
    übergeordneten Ebenen, auf denen die Beobachtungen unabhängig sind.
    """
    print("\n── Robustheit gegen die Staffelung des Laufs ───────────────")
    ebenen = (("Einzelentwurf", None),
              ("Sequenz", "id_sequenz"),
              ("Rückgrat", "id_rueckgrat"))
    ergebnis: dict = {}
    for spalte in ("pae_interaction", "dG_separated/dSASAx100"):
        print(f"  {spalte}")
        for name, schluessel in ebenen:
            if schluessel is None:
                a = d[spalte][d["terminus"] == "N-Term"]
                b = d[spalte][d["terminus"] == "C-Term"]
            else:
                einheiten = {}
                for kennung, terminus, wert in zip(
                        d[schluessel], d["terminus"], d[spalte]):
                    einheiten.setdefault((kennung, terminus), []).append(wert)
                a = np.array([np.median(v) for (_, t), v in einheiten.items()
                              if t == "N-Term"])
                b = np.array([np.median(v) for (_, t), v in einheiten.items()
                              if t == "C-Term"])
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            r = rang_biserial(a, b, u)
            print(f"    {name:14s} n = {len(a):5d} / {len(b):5d}   "
                  f"Median N {np.median(a):8.3f}  C {np.median(b):8.3f}   "
                  f"U = {u:.5g}   p = {p:.3g}   r = {r:+.3f}")
            ergebnis.setdefault(spalte, {})[name] = dict(
                n_n=len(a), n_c=len(b), u=float(u), p=float(p), r=float(r),
                med_n=float(np.median(a)), med_c=float(np.median(b)))
    return ergebnis


# ── Abbildungen ─────────────────────────────────────────────────────────────

def abb_filter(d, ziel: Path) -> None:
    """Abb. 5.1 — die beiden Konfidenzfilter trennen die Kandidaten kaum."""
    fig, achsen = plt.subplots(1, 2, figsize=(TEXTBREITE_IN, 2.5))

    ax = achsen[0]
    ax.hist(d["plddt_binder"], bins=60, range=(78, 100),
            color="#5B5B5B", edgecolor="none")
    ax.axvline(SCHWELLE_PLDDT, color="#B3271E", lw=1.1, ls="--")
    ax.annotate("Schwelle 80", xy=(SCHWELLE_PLDDT, ax.get_ylim()[1] * 0.86),
                xytext=(3.5, 0), textcoords="offset points",
                color="#B3271E", fontsize=8, va="center")
    ax.set_xlabel(r"\texttt{plddt\_binder}")
    ax.set_ylabel("Anzahl Designs")
    ax.set_xlim(78, 100)
    ax.xaxis.set_major_formatter(komma)
    ax.yaxis.set_major_formatter(komma)
    ax.set_title(r"\textbf{a}", loc="left", fontsize=9)

    ax = achsen[1]
    ax.hist(d["pae_interaction"], bins=60, color="#5B5B5B", edgecolor="none")
    ax.axvline(SCHWELLE_PAE, color="#B3271E", lw=1.1, ls="--")
    ax.annotate("Schwelle 10", xy=(SCHWELLE_PAE, ax.get_ylim()[1] * 0.86),
                xytext=(3.5, 0), textcoords="offset points",
                color="#B3271E", fontsize=8, va="center")
    ax.set_xlabel(r"\texttt{pae\_interaction}")
    ax.set_ylabel("Anzahl Designs")
    ax.xaxis.set_major_formatter(komma)
    ax.yaxis.set_major_formatter(komma)
    ax.set_title(r"\textbf{b}", loc="left", fontsize=9)

    fig.tight_layout(pad=0.4)
    fig.savefig(ziel, bbox_inches="tight")
    plt.close(fig)
    print(f"  geschrieben: {ziel}")


def abb_verankerung(d, ziel: Path) -> None:
    """Abb. 5.2 — Verteilungen der beiden Verankerungen im Vergleich."""
    fig, achsen = plt.subplots(1, 2, figsize=(TEXTBREITE_IN, 2.7))
    reihenfolge = ["N-Term", "C-Term"]

    for ax, spalte, label in (
            (achsen[0], "pae_interaction", r"\texttt{pae\_interaction}"),
            (achsen[1], "dG_separated/dSASAx100",
             r"\texttt{dG\_separated}/\texttt{dSASA}$\times$100")):
        gruppen = [d[spalte][d["terminus"] == t] for t in reihenfolge]
        teile = ax.violinplot(gruppen, showextrema=False, widths=0.75)
        for koerper, t in zip(teile["bodies"], reihenfolge):
            koerper.set_facecolor(FARBE[t])
            koerper.set_alpha(0.45)
            koerper.set_edgecolor(FARBE[t])
            koerper.set_linewidth(0.6)
        kasten = ax.boxplot(gruppen, widths=0.11, showfliers=False,
                            medianprops=dict(color="black", lw=1.1),
                            boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6),
                            capprops=dict(lw=0.6), patch_artist=True)
        for feld in kasten["boxes"]:
            feld.set_facecolor("white")
        for i, g in enumerate(gruppen, start=1):
            ax.annotate(komma(round(float(np.median(g)), 2)),
                        xy=(i + 0.30, np.median(g)), fontsize=8,
                        va="center", color=FARBE[reihenfolge[i - 1]])
        ax.set_xticks([1, 2])
        ax.set_xticklabels([BESCHRIFTUNG[t] for t in reihenfolge])
        ax.set_ylabel(label)
        ax.yaxis.set_major_formatter(komma)

    achsen[0].set_title(r"\textbf{a}", loc="left", fontsize=9)
    achsen[1].set_title(r"\textbf{b}", loc="left", fontsize=9)
    fig.tight_layout(pad=0.4)
    fig.savefig(ziel, bbox_inches="tight")
    plt.close(fig)
    print(f"  geschrieben: {ziel}")


def abb_streuung(d, ziel: Path) -> None:
    """Abb. 5.3 — Grenzflächenenergie gegen Interface-PAE, mit Pareto-Front."""
    fig, ax = plt.subplots(figsize=(TEXTBREITE_IN, 3.4))
    x_all, y_all = d["pae_interaction"], d["dG_separated/dSASAx100"]
    for t in ("N-Term", "C-Term"):
        m = d["terminus"] == t
        ax.scatter(x_all[m], y_all[m], s=2.5, alpha=0.18, linewidths=0,
                   color=FARBE[t], label=BESCHRIFTUNG[t], rasterized=True)

    front = pareto_front(x_all, y_all)
    ordnung = front[np.argsort(x_all[front])]
    ax.plot(x_all[ordnung], y_all[ordnung], color="black", lw=0.9,
            marker="o", markersize=2.6, markerfacecolor="white",
            markeredgewidth=0.6, label="Pareto-Front", zorder=5)

    ax.set_xlabel(r"\texttt{pae\_interaction} (kleiner ist besser)")
    ax.set_ylabel(r"\texttt{dG\_separated}/\texttt{dSASA}$\times$100"
                  r" (negativer ist besser)")
    ax.xaxis.set_major_formatter(komma)
    ax.yaxis.set_major_formatter(komma)
    leg = ax.legend(loc="upper right", markerscale=3, handletextpad=0.5)
    for handle in leg.legend_handles[:2]:
        handle.set_alpha(1.0)
    fig.tight_layout(pad=0.4)
    fig.savefig(ziel, bbox_inches="tight", dpi=600)
    plt.close(fig)
    zusammensetzung = {t: int((d["terminus"][front] == t).sum())
                       for t in ("N-Term", "C-Term")}
    print(f"  geschrieben: {ziel} (Pareto-Front: {len(front)} Designs, "
          f"davon N-terminal {zusammensetzung['N-Term']}, "
          f"C-terminal {zusammensetzung['C-Term']})")
    for i in front[np.argsort(x_all[front])]:
        print(f"      {d['description'][i]:42s} pae {x_all[i]:5.2f}  "
              f"dG/dSASA {y_all[i]:6.2f}")


def abb_laenge(d, ziel: Path) -> None:
    """Abb. 5.4 — Interface-PAE in Abhängigkeit von der Verlängerungslänge."""
    fig, ax = plt.subplots(figsize=(TEXTBREITE_IN, 2.8))
    for t in ("N-Term", "C-Term"):
        m = d["terminus"] == t
        laengen = sorted(set(d["lin"][m]))
        med, u, o = [], [], []
        for L in laengen:
            w = d["pae_interaction"][m & (d["lin"] == L)]
            q1, q2, q3 = np.percentile(w, [25, 50, 75])
            med.append(q2)
            u.append(q2 - q1)
            o.append(q3 - q2)
        ax.errorbar(laengen, med, yerr=[u, o], color=FARBE[t], lw=1.2,
                    marker="o", markersize=4, capsize=2.5, elinewidth=0.8,
                    label=BESCHRIFTUNG[t])
    ax.set_xlabel("Zahl der angefügten Aminosäuren")
    ax.set_ylabel(r"\texttt{pae\_interaction}")
    ax.set_xticks(range(1, 9))
    ax.xaxis.set_major_formatter(komma)
    ax.yaxis.set_major_formatter(komma)
    ax.legend(loc="upper left")
    fig.tight_layout(pad=0.4)
    fig.savefig(ziel, bbox_inches="tight")
    plt.close(fig)
    print(f"  geschrieben: {ziel}")


def abb_temperatur(d, ziel: Path) -> None:
    """Abb. 5.5 — Interface-PAE nach Sampling-Temperatur (Nullbefund)."""
    fig, ax = plt.subplots(figsize=(TEXTBREITE_IN, 2.8))
    temperaturen = sorted(set(d["temp"]))
    breite = 0.34
    for versatz, t in zip((-breite / 2, breite / 2), ("N-Term", "C-Term")):
        m = d["terminus"] == t
        gruppen = [d["pae_interaction"][m & (d["temp"] == T)]
                   for T in temperaturen]
        pos = np.arange(len(temperaturen)) + versatz
        kasten = ax.boxplot(gruppen, positions=pos, widths=breite * 0.82,
                            showfliers=False, patch_artist=True,
                            medianprops=dict(color="black", lw=1.0),
                            boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6),
                            capprops=dict(lw=0.6))
        for feld in kasten["boxes"]:
            feld.set_facecolor(FARBE[t])
            feld.set_alpha(0.55)
            feld.set_edgecolor(FARBE[t])
        ax.plot([], [], color=FARBE[t], lw=5, alpha=0.55,
                label=BESCHRIFTUNG[t])
    ax.set_xticks(range(len(temperaturen)))
    ax.set_xticklabels([komma(T) for T in temperaturen])
    ax.set_xlabel("Sampling-Temperatur $T$ der Sequenzgenerierung")
    ax.set_ylabel(r"\texttt{pae\_interaction}")
    ax.yaxis.set_major_formatter(komma)
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout(pad=0.4)
    fig.savefig(ziel, bbox_inches="tight")
    plt.close(fig)
    print(f"  geschrieben: {ziel}")


# ── Kandidatentabellen ──────────────────────────────────────────────────────

def tabelle_kandidaten(d, ziel: Path, anzahl: int = 10) -> dict:
    """Schreibt die besten Kandidaten je Verankerung als LaTeX-Tabelle."""
    zeilen = [
        "% Automatisch erzeugt von daten/scores/auswertung.py — nicht von Hand ändern.",
        r"\scriptsize",
        r"\begin{tabular}{rlrrrr}",
        r"\toprule",
        r"Rang & Design & \pae{} & \code{dG}/\code{dSASA} & "
        r"\code{dSASA_int} & \plddt{} \\",
        r"\midrule",
    ]
    beste: dict = {}
    for t in ("N-Term", "C-Term"):
        m = d["terminus"] == t
        gueltig = m & (d["plddt_binder"] > SCHWELLE_PLDDT) \
            & (d["pae_interaction"] < SCHWELLE_PAE)
        idx = np.where(gueltig)[0]
        idx = idx[np.argsort(d["dG_separated/dSASAx100"][idx])][:anzahl]
        beste[t] = idx
        if t == "C-Term":
            zeilen.append(r"\midrule")
        zeilen.append(
            r"\multicolumn{6}{l}{\textit{" + BESCHRIFTUNG[t]
            + r"e Verankerung}} \\[2pt]")
        for rang, i in enumerate(idx, start=1):
            # Der Zielbezeichner 7Y64 ist in allen Namen gleich und entfällt.
            name = d["description"][i].replace("_7Y64", "")
            zeilen.append(
                f"{rang} & \\code{{{name}}} & "
                f"{komma_fest(d['pae_interaction'][i], 2)} & "
                f"{komma_fest(d['dG_separated/dSASAx100'][i], 2)} & "
                f"{komma_fest(d['dSASA_int'][i], 0)} & "
                f"{komma_fest(d['plddt_binder'][i], 2)} \\\\")
    zeilen += [r"\bottomrule", r"\end{tabular}"]
    ziel.write_text("\n".join(zeilen) + "\n")
    print(f"  geschrieben: {ziel}")

    print("\n── Beste Kandidaten (Rangfolge nach dG/dSASA) ──────────────")
    for t, idx in beste.items():
        print(f"  {BESCHRIFTUNG[t]}:")
        for rang, i in enumerate(idx[:5], start=1):
            print(f"    {rang}. {d['description'][i]:42s} "
                  f"pae {d['pae_interaction'][i]:5.2f}  "
                  f"dG/dSASA {d['dG_separated/dSASAx100'][i]:6.2f}  "
                  f"dSASA {d['dSASA_int'][i]:7.1f}")
    return beste


def tabelle_pareto(d, ziel: Path) -> None:
    """Schreibt die pareto-optimalen Entwürfe mit ihren Energietermen.

    Anders als die Kandidatentabelle führt diese Übersicht auch die Kenngrößen
    auf, die nicht in die Auswahl eingegangen sind: die Zahl der Wasserstoff-
    brücken über die Grenzfläche, die vergraben gebliebenen unabgesättigten
    Partner und die Zahl der beteiligten Reste. Sie erlaubt damit, die in
    Kapitel 5 berichtete Rangfolge an den einzelnen Entwürfen nachzuvollziehen.
    """
    front = pareto_front(d["pae_interaction"], d["dG_separated/dSASAx100"])
    # aufsteigend nach Interface-PAE, damit der beste Entwurf oben steht
    front = front[np.argsort(d["pae_interaction"][front])]

    zeilen = [
        "% Automatisch erzeugt von daten/scores/auswertung.py"
        " — nicht von Hand ändern.",
        r"\scriptsize",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"Design & \pae{} & \code{dG_sep} & \code{dG}/\code{dSASA} & "
        r"\code{dSASA} & H-Br. & unabg. & \code{nres} \\",
        r"\midrule",
    ]
    for i in front:
        name = d["description"][i].replace("_7Y64", "")
        zeilen.append(
            f"\\code{{{name}}} & "
            f"{komma_fest(d['pae_interaction'][i], 2)} & "
            f"{komma_fest(d['dG_separated'][i], 1)} & "
            f"{komma_fest(d['dG_separated/dSASAx100'][i], 2)} & "
            f"{komma_fest(d['dSASA_int'][i], 0)} & "
            f"{komma_fest(d['hbonds_int'][i], 0)} & "
            f"{komma_fest(d['delta_unsatHbonds'][i], 0)} & "
            f"{komma_fest(d['nres_int'][i], 0)} \\\\")
    zeilen += [r"\bottomrule", r"\end{tabular}"]
    ziel.write_text("\n".join(zeilen) + "\n")
    print(f"  geschrieben: {ziel} ({len(front)} pareto-optimale Entwürfe)")


def main() -> int:
    wurzel = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scores", nargs="?",
        default=wurzel / "daten/scores/rosetta_alphafold_concatenated_with_all_af.sc",
        type=Path, help="Rosetta-Score-Datei mit AlphaFold-Spalten")
    parser.add_argument("--plots", default=wurzel / "figures/plots", type=Path)
    parser.add_argument("--tabellen", default=wurzel / "appendix", type=Path)
    args = parser.parse_args()

    print(f"Lese {args.scores}")
    d = lade_scores(args.scores)
    statistik(d)
    grenzflaechen_guete(d)
    laengenkontrolle(d)
    robustheit_staffelung(d)

    args.plots.mkdir(parents=True, exist_ok=True)
    print("\n── Abbildungen ─────────────────────────────────────────────")
    abb_filter(d, args.plots / "res_filterwirkung.pdf")
    abb_verankerung(d, args.plots / "res_verankerung.pdf")
    abb_streuung(d, args.plots / "res_pareto.pdf")
    abb_laenge(d, args.plots / "res_laenge.pdf")
    abb_temperatur(d, args.plots / "res_temperatur.pdf")

    tabelle_kandidaten(d, args.tabellen / "tab_kandidaten.tex")
    tabelle_pareto(d, args.tabellen / "tab_pareto.tex")
    print("\nFertig.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
