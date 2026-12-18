#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kontaktanalyse der vorhergesagten C5aR1-Peptidkomplexe.

Liest die vier vorliegenden Strukturmodelle der Design-Pipeline und bestimmt
fuer jeden Rest des Peptids, wie stark er an der Grenzflaeche beteiligt ist.
Dazu dienen zwei Masse:

  Kontakte   Zahl der Paare aus einem Schweratom des Rests und einem
             Schweratom des Rezeptors mit einem Abstand unter 4,5 Angstroem.
             Dieses Mass beschreibt den unmittelbaren Kontakt.

  Umgebung   Zahl der Schweratome des Rezeptors im Umkreis von 10 Angstroem
             um den Rest. Dieses Mass beschreibt, wie tief der Rest von
             Rezeptormasse umgeben ist, und unterscheidet damit einen Rest in
             der Bindungstasche von einem Rest an der offenen Oberflaeche.

Jeder Rest wird ausserdem danach unterschieden, ob er zum konservierten Kern
HKDMQLGR gehoert oder zur entworfenen Verlaengerung. Daraus ergibt sich, ob
die entworfenen Reste tatsaechlich zur Grenzflaeche beitragen.

Erzeugt Abbildung 5.6 und die zugehoerige Tabelle in Kapitel 5.

Aufruf (aus dem Projektwurzelverzeichnis):
    python3 daten/strukturen/kontaktanalyse.py

Nils Scheland, BeLL 2026/2027
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402

# ── Typografie: identisch zur schriftlichen Arbeit ───────────────────────────
TEXTBREITE_PT = 398.3386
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

FARBE = {"N-Term": "#2F5C8A", "C-Term": "#C2601C"}
FARBE_KERN = "#B9B9B9"

KERN = "HKDMQLGR"
GRENZE_KONTAKT = 4.5     # Angstroem
GRENZE_UMGEBUNG = 10.0   # Angstroem

DREI_ZU_EINS = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}

WURZEL = Path(__file__).resolve().parents[2]
VERZEICHNIS = WURZEL / "daten" / "strukturen" / "designs"
ZIEL_ABB = WURZEL / "figures" / "plots"
ZIEL_TAB = WURZEL / "chapters"

NAMENSMUSTER = re.compile(r"^(\d+)_\w+?_(N-Term|C-Term)_lin(\d+)_")


def komma(x: float, stellen: int = 1) -> str:
    """Zahl mit deutschem Dezimalkomma und fester Stellenzahl."""
    s = f"{x:.{stellen}f}".replace(".", ",")
    return (r"$-$" + s[1:]) if s.startswith("-") else s


# ── Einlesen ────────────────────────────────────────────────────────────────
def lies_pdb(pfad: Path) -> dict:
    """Liest ein Strukturmodell und trennt Rezeptor- von Peptidkette.

    Wasserstoffatome werden uebergangen; sie sind in den Modellen ohnehin
    nicht durchgaengig vorhanden und wuerden die Kontaktzahlen verfaelschen.
    Die laengere der beiden Ketten ist der Rezeptor.
    """
    ketten: dict[str, dict[int, tuple[str, list]]] = {}
    for zeile in pfad.open():
        if not zeile.startswith("ATOM"):
            continue
        if zeile[76:78].strip() == "H" or zeile[12:16].strip().startswith("H"):
            continue
        kette = zeile[21]
        nummer = int(zeile[22:26])
        name = zeile[17:20].strip()
        xyz = [float(zeile[30 + 8 * i:38 + 8 * i]) for i in range(3)]
        eintrag = ketten.setdefault(kette, {}).setdefault(nummer, (name, []))
        eintrag[1].append(xyz)

    nach_laenge = sorted(ketten, key=lambda k: -len(ketten[k]))
    rezeptor, peptid = nach_laenge[0], nach_laenge[1]

    reste = sorted(ketten[peptid])
    sequenz = "".join(DREI_ZU_EINS.get(ketten[peptid][r][0], "X") for r in reste)
    atome_rezeptor = np.array(
        [xyz for r in sorted(ketten[rezeptor]) for xyz in ketten[rezeptor][r][1]])

    return {
        "sequenz": sequenz,
        "reste": [(r, ketten[peptid][r][0]) for r in reste],
        "peptid_atome": [np.array(ketten[peptid][r][1]) for r in reste],
        "rezeptor_atome": atome_rezeptor,
    }


# ── Auswertung eines Modells ────────────────────────────────────────────────
def werte_modell_aus(pfad: Path) -> dict:
    """Berechnet Kontakt- und Umgebungszahlen je Peptidrest."""
    m = lies_pdb(pfad)
    treffer = NAMENSMUSTER.match(pfad.name)
    verankerung = treffer.group(2)
    laenge_verl = int(treffer.group(3))

    beginn_kern = m["sequenz"].find(KERN)
    if beginn_kern < 0:
        raise ValueError(f"Kern {KERN} nicht gefunden in {pfad.name}")

    kontakte, umgebung, rolle = [], [], []
    for i, atome in enumerate(m["peptid_atome"]):
        abstand = np.linalg.norm(
            atome[:, None, :] - m["rezeptor_atome"][None, :, :], axis=2)
        kontakte.append(int((abstand < GRENZE_KONTAKT).sum()))
        umgebung.append(int((abstand.min(axis=0) < GRENZE_UMGEBUNG).sum()))
        rolle.append("Kern" if beginn_kern <= i < beginn_kern + len(KERN)
                     else "Entwurf")

    return {
        "name": pfad.stem.replace("_7Y64", "").replace("_afpred", ""),
        "verankerung": verankerung,
        "laenge_verl": laenge_verl,
        "sequenz": m["sequenz"],
        "kontakte": np.array(kontakte),
        "umgebung": np.array(umgebung),
        "rolle": np.array(rolle),
    }


# ── Abbildung ───────────────────────────────────────────────────────────────
def abb_kontakte(modelle: list[dict]) -> None:
    """Kontaktprofile der vier Modelle, Kern und Verlaengerung getrennt."""
    fig, achsen = plt.subplots(
        len(modelle), 1, figsize=(TEXTBREITE_IN, 0.95 * len(modelle) + 0.9),
        sharex=False)

    hoechstwert = max(m["kontakte"].max() for m in modelle)

    for ax, m in zip(achsen, modelle):
        farben = [FARBE_KERN if r == "Kern" else FARBE[m["verankerung"]]
                  for r in m["rolle"]]
        positionen = np.arange(1, len(m["sequenz"]) + 1)
        ax.bar(positionen, m["kontakte"], color=farben, width=0.75, linewidth=0)
        ax.set_xticks(positionen)
        ax.set_xticklabels(list(m["sequenz"]), fontsize=7)
        ax.set_ylim(0, hoechstwert * 1.18)
        ax.set_ylabel("Kontakte", fontsize=8)
        kennung = ("C-terminal" if m["verankerung"] == "C-Term" else "N-terminal")
        ax.text(0.012, 0.88, f"{kennung}, Verlängerung um {m['laenge_verl']}",
                transform=ax.transAxes, fontsize=8, va="top")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    achsen[-1].set_xlabel("Peptidsequenz (grau: konservierter Kern HKDMQLGR)",
                          fontsize=8)
    fig.tight_layout(pad=0.4)
    ZIEL_ABB.mkdir(parents=True, exist_ok=True)
    fig.savefig(ZIEL_ABB / "res_kontakte.pdf", bbox_inches="tight")
    plt.close(fig)


# ── Tabelle ─────────────────────────────────────────────────────────────────
def tabelle(modelle: list[dict]) -> None:
    """Schreibt die Kontaktuebersicht als vollstaendige LaTeX-Tabelle.

    Die Tabelle wird samt Praeambel und Kopfzeile erzeugt, weil ein blosser
    Zeilenrumpf nicht mit \\input in eine bestehende tabular-Umgebung geladen
    werden kann: Das Dateiende faellt dann mitten in die Ausrichtung.
    """
    kopf = [
        r"% Automatisch erzeugt von daten/strukturen/kontaktanalyse.py"
        r" -- nicht von Hand aendern.",
        r"\footnotesize",
        r"\begin{tabular}{llrrrc}",
        r"  \toprule",
        r"  & & \multicolumn{2}{c}{Kontakte je Rest}"
        r" & \multicolumn{2}{c}{Verlängerung} \\",
        r"  \cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"  Verankerung & Peptidsequenz & Kern & Verl."
        r" & Umgeb. & ohne Kontakt \\",
        r"  \midrule",
    ]
    zeilen = []
    for m in modelle:
        ist_kern = m["rolle"] == "Kern"
        entwurf = ~ist_kern
        ohne = int((m["kontakte"][entwurf] == 0).sum())
        kennung = "C-terminal" if m["verankerung"] == "C-Term" else "N-terminal"
        zeilen.append(
            f"  {kennung} & \\code{{{m['sequenz']}}} & "
            f"{komma(m['kontakte'][ist_kern].mean())} & "
            f"{komma(m['kontakte'][entwurf].mean())} & "
            f"{komma(m['umgebung'][entwurf].mean(), 0)} & "
            f"{ohne} von {int(entwurf.sum())} \\\\")

    fuss = [r"  \bottomrule", r"\end{tabular}"]
    (ZIEL_TAB / "tab_kontakte.tex").write_text(
        "\n".join(kopf + zeilen + fuss) + "\n", encoding="utf-8")


# ── Hauptprogramm ───────────────────────────────────────────────────────────
def main() -> None:
    pfade = sorted(VERZEICHNIS.glob("*.pdb"))
    if not pfade:
        raise SystemExit(f"Keine Strukturmodelle in {VERZEICHNIS}")

    modelle = [werte_modell_aus(p) for p in pfade]
    # N-terminales Modell zuerst, danach die C-terminalen nach Laenge.
    modelle.sort(key=lambda m: (m["verankerung"] != "N-Term", m["laenge_verl"]))

    for m in modelle:
        ist_kern = m["rolle"] == "Kern"
        entwurf = ~ist_kern
        print(f"\n{m['name']}  ({m['sequenz']})")
        print(f"  Kern      Kontakte/Rest {m['kontakte'][ist_kern].mean():5.1f}"
              f"   Umgebung/Rest {m['umgebung'][ist_kern].mean():6.1f}")
        print(f"  Entwurf   Kontakte/Rest {m['kontakte'][entwurf].mean():5.1f}"
              f"   Umgebung/Rest {m['umgebung'][entwurf].mean():6.1f}"
              f"   ohne Kontakt: {(m['kontakte'][entwurf] == 0).sum()}"
              f"/{entwurf.sum()}")

    for verankerung in ("N-Term", "C-Term"):
        teil = [m for m in modelle if m["verankerung"] == verankerung]
        if not teil:
            continue
        k = np.concatenate([m["kontakte"][m["rolle"] == "Entwurf"] for m in teil])
        u = np.concatenate([m["umgebung"][m["rolle"] == "Entwurf"] for m in teil])
        print(f"\n{verankerung}: entworfene Reste n={len(k)}  "
              f"Kontakte/Rest {k.mean():.1f}  Umgebung/Rest {u.mean():.1f}  "
              f"ohne Kontakt {(k == 0).sum()}")

    abb_kontakte(modelle)
    tabelle(modelle)
    print(f"\nAbbildung: {ZIEL_ABB / 'res_kontakte.pdf'}")
    print(f"Tabelle:   {ZIEL_TAB / 'tab_kontakte.tex'}")


if __name__ == "__main__":
    main()
