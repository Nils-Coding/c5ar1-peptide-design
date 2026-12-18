# Computergestütztes Design von Peptidinhibitoren für den Komplementrezeptor C5aR1

Analysecode und Primärdaten zur Besonderen Lernleistung (BeLL) von **Nils Scheland**,
Wilhelm-Ostwald-Gymnasium Leipzig, Fach Biologie, Schuljahr 2026/2027.

Dieses Repositorium enthält alles, was nötig ist, um die in Kapitel 5 der Arbeit
berichteten Kennzahlen, Signifikanztests und Abbildungen aus den unveränderten
Primärdaten neu zu erzeugen.

> **English summary.** Analysis code and primary data for a secondary-school
> research thesis on the computational design of peptide inhibitors targeting the
> human complement receptor C5aR1. A four-stage pipeline (RFdiffusion →
> LigandMPNN → Rosetta → AlphaFold2) produced 15 000 designs; the scripts here
> reproduce every number and figure reported in the thesis from the raw score file.

## Fragestellung

Der Komplementrezeptor **C5aR1** (UniProt [P21730](https://www.uniprot.org/uniprotkb/P21730),
350 Aminosäuren) ist ein G-Protein-gekoppelter Rezeptor und ein etabliertes
Angriffsziel bei entzündlichen Erkrankungen. Ziel der Arbeit war, mit einer
vierstufigen Entwurfspipeline Peptide zu finden, die an seine orthosterische
Bindungstasche binden. Verglichen wurden dabei zwei Verankerungen des Binders,
eine **N-terminale** und eine **C-terminale**.

Als Zielstruktur diente **PDB [7Y64](https://www.rcsb.org/structure/7Y64)**,
Kette D, Reste 22–314; die Zielregion umfasst 27 Reste der orthosterischen Tasche.

## Pipeline

| Stufe | Programm | Aufgabe |
|---|---|---|
| 1 | RFdiffusion | Erzeugung der Peptidrückgrate |
| 2 | LigandMPNN | Sequenzbelegung der Rückgrate |
| 3 | Rosetta (REF15, InterfaceAnalyzer) | energetische Bewertung der Grenzfläche |
| 4 | AlphaFold2 (`model_1_ptm`, Vorhersage mit Startschätzung) | Validierung der Komplexgeometrie |

Die Pipeline selbst lief auf einem Hochleistungsrechenzentrum und ist **nicht**
Teil dieses Repositoriums. Hier liegen ihre Ergebnisse und deren Auswertung.

## Inhalt

```
daten/
  scores/
    rosetta_alphafold_concatenated_with_all_af.sc   Primärdaten, 15 000 Designs
    auswertung.py                                   Auswertung → alle Zahlen und Abbildungen
    plot_scores.py                                  eigenständiger interaktiver Streuplot
  strukturen/
    7y64.cif                                        Zielstruktur aus der PDB
    designs/                                        vier Komplexmodelle der Pipeline
    kontaktanalyse.py                               Grenzflächenanalyse dieser Modelle
```

## Die Primärdaten

`rosetta_alphafold_concatenated_with_all_af.sc` ist eine Rosetta-Score-Datei im
Textformat: Zeile 1 enthält die Sequenzen, Zeile 2 die 52 Spaltenköpfe, danach
folgt je Zeile ein Design.

- **15 000 Designs**, davon 9 000 mit N-terminaler und 6 000 mit C-terminaler
  Verankerung
- **Rosetta-Spalten**, u. a. `total_score`, `dG_separated`, `dG_separated/dSASAx100`,
  `dSASA_int`, `hbonds_int`, `sc_value`
- **AlphaFold2-Spalten**, u. a. `plddt_binder`, `plddt_target`, `pae_interaction`,
  `pae_binder`, `binder_aligned_rmsd`
- Die Entwurfsparameter jedes Designs (Verankerung, Länge, Sampling-Temperatur)
  sind im Feld `description` verschlüsselt und werden von `auswertung.py` daraus
  rekonstruiert.

> **Wichtig für die Nachnutzung:** Die Spalte `packstat` existiert, ist aber für
> alle 15 000 Designs `0.000`. Sie wurde in diesem Lauf nicht berechnet und darf
> nicht als Maß der Packungsdichte gelesen werden. Die Arbeit diskutiert diese
> Lücke in Kapitel 6.

Die in der Arbeit verwendeten Filterkriterien sind `plddt_binder > 80`,
`pae_interaction < 10` und ein möglichst negatives `dG_separated/dSASAx100`.

## Ausführen

Voraussetzungen: Python 3.11 oder neuer, dazu `numpy`, `scipy` und `matplotlib`;
für `plot_scores.py` zusätzlich `pandas` und `plotly`. Die Abbildungen werden über
das PGF-Backend gesetzt und benötigen daher eine LaTeX-Installation mit `pdflatex`.

```bash
pip install numpy scipy matplotlib pandas plotly

python3 daten/scores/auswertung.py          # Kennzahlen, Signifikanztests, Abb. 5.1–5.5
python3 daten/strukturen/kontaktanalyse.py  # Grenzflächenanalyse der vier Modelle
```

Beide Programme sind deterministisch: Aus der unveränderten Score-Datei entstehen
bei jedem Aufruf dieselben Zahlen und dieselben Abbildungen.

## Lizenz

Der Code steht unter der [MIT-Lizenz](LICENSE). Die Primärdaten stehen unter
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.de). Die Zielstruktur
`7y64.cif` stammt aus der [Protein Data Bank](https://www.rcsb.org/structure/7Y64)
und unterliegt deren Nutzungsbedingungen.
