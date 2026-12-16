"""Eigene Auswertung von v5 und bodennaher v7. Keine neuen Modellvorhersagen."""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import numpy as np
import csv

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", type=Path)
args = parser.parse_args()

basis = Path("/cfs/earth/scratch/troxlflo/BA/data/qa")
versionen = {
    "v5_ohne_hoehenfilter": basis / "manual_rescore_v5_1181190",
    "v7_bodennah": basis / "manual_ground_v7_1314808",
}
dateilisten = {
    version: {p.name for p in ordner.glob("*_predictions.npz")}
    for version, ordner in versionen.items()
}
if len(dateilisten["v5_ohne_hoehenfilter"]) != 53 or len(set(map(frozenset, dateilisten.values()))) != 1:
    raise ValueError("Erwartet werden dieselben 53 Modelldateien in beiden Ordnern.")

ziel = args.output_dir or basis / (
    "eigene_auswertung_v5_v7_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)
ziel = ziel.resolve()
for eingabe in versionen.values():
    eingabe = eingabe.resolve()
    if ziel == eingabe or eingabe in ziel.parents or ziel in eingabe.parents:
        raise ValueError("Ausgabeordner überschneidet sich mit Eingaben.")
ziel.mkdir(parents=True, exist_ok=False)
vorhersage_signaturen = {}
zusammenfassung = {}

for version, ordner in versionen.items():
    print("\nAUSWERTUNG:", version)
    ausgabe = ziel / version
    ausgabe.mkdir()
    referenz_hash = None
    dateien = sorted(ordner.glob("*_predictions.npz"))
    print("Gefundene Modelle:", len(dateien))

    klassennamen = [
        "Wasser",
        "Baumkrone",
        "Niedrige Vegetation",
        "Versiegelt",
        "Gebäude",
        "Kies"
    ]
    ergebnisse_binaer = []
    # Jede Ergebnisdatei einzeln auswerten
    for dateipfad in dateien:
        modellname = dateipfad.stem.replace("_predictions", "")
        print(f"\nModell: {modellname}")

        with np.load(dateipfad, allow_pickle=False) as daten:
            vorhersagen = daten["predictions"]
            referenzen = daten["labels"]
            indices = daten["indices"]

        if vorhersagen.shape != referenzen.shape or vorhersagen.dtype.kind not in "iu" or referenzen.dtype.kind not in "iu":
            raise ValueError("Ungültige Form oder Datentypen: " + modellname)
        if not np.all((referenzen >= -1) & (referenzen < 6)) or not np.all((vorhersagen >= 0) & (vorhersagen < 6)):
            raise ValueError("Ungültige Klassen: " + modellname)
        signatur = (hashlib.sha256(vorhersagen.tobytes()).hexdigest(), indices.tolist())
        if version == "v5_ohne_hoehenfilter":
            vorhersage_signaturen[modellname] = signatur
        elif vorhersage_signaturen[modellname] != signatur:
            raise ValueError("Vorhersagen oder Tile-Reihenfolge unterscheiden sich: " + modellname)
        referenz_signatur = hashlib.sha256(referenzen.tobytes()).hexdigest()
        if referenz_hash is None:
            referenz_hash = referenz_signatur
        elif referenz_hash != referenz_signatur:
            raise ValueError("Referenzen unterscheiden sich zwischen Modellen")

        # Nur Punkte mit gültiger manueller Referenz auswählen
        gueltig = referenzen >= 0
        referenzen_gueltig = referenzen[gueltig]
        vorhersagen_gueltig = vorhersagen[gueltig]

        # Accuracy gegen die sechs Referenzklassen
        if not len(referenzen_gueltig):
            raise ValueError("Keine bewertbaren Punkte: " + modellname)

        richtig = vorhersagen_gueltig == referenzen_gueltig
        accuracy = richtig.mean()
        print(f"Accuracy auf gültigen Referenzpunkten: {accuracy:.2%}")

        # Binäre Accuracy: Klasse 3 und 4 gelten als versiegelt
        referenzen_versiegelt = np.isin(referenzen_gueltig, [3, 4])
        vorhersagen_versiegelt = np.isin(vorhersagen_gueltig, [3, 4])

        accuracy_binaer = (
            referenzen_versiegelt == vorhersagen_versiegelt
        ).mean()

        print(f"Binäre Accuracy: {accuracy_binaer:.2%}")

        # Binäre Konfusionsmatrix erstellen
        # 0 = unversiegelt, 1 = versiegelt
        matrix_binaer = np.zeros((2, 2), dtype=int)

        np.add.at(
            matrix_binaer,
            (
                referenzen_versiegelt.astype(int),
                vorhersagen_versiegelt.astype(int)
            ),
            1
        )

        print("Binäre Konfusionsmatrix:")
        print(matrix_binaer)

        binaere_klassennamen = ["Unversiegelt", "Versiegelt"]

        for nummer, name in enumerate(binaere_klassennamen):
            richtig = matrix_binaer[nummer, nummer]
            referenz_anzahl = matrix_binaer[nummer].sum()
            vorhersage_anzahl = matrix_binaer[:, nummer].sum()

            precision = (
                richtig / vorhersage_anzahl
                if vorhersage_anzahl > 0 else np.nan
            )

            recall = (
                richtig / referenz_anzahl
                if referenz_anzahl > 0 else np.nan
            )

            nenner_f1 = referenz_anzahl + vorhersage_anzahl
            f1 = (
                2 * richtig / nenner_f1
                if nenner_f1 > 0 else np.nan
            )

            vereinigung = referenz_anzahl + vorhersage_anzahl - richtig
            iou = (
                richtig / vereinigung
                if vereinigung > 0 else np.nan
            )
            ergebnisse_binaer.append({
                "Version": version,
                "Modell": modellname,
                "Bewertete_Eintraege": int(matrix_binaer.sum()),
                "Klasse": name,
                "Accuracy_binaer": accuracy_binaer,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "IoU": iou
            })

            print(f"\nBinäre Klasse: {name}")
            print(f"Precision: {precision:.2%}")
            print(f"Recall: {recall:.2%}")
            print(f"F1: {f1:.2%}")
            print(f"IoU: {iou:.2%}")

        binaere_iou = [r["IoU"] for r in ergebnisse_binaer[-2:]]
        binaere_f1 = [r["F1"] for r in ergebnisse_binaer[-2:]]
        miou_binaer = float(np.nanmean(binaere_iou))
        macro_f1_binaer = float(np.nanmean(binaere_f1))
        for eintrag in ergebnisse_binaer[-2:]:
            eintrag["mIoU_binaer"] = miou_binaer
            eintrag["Macro_F1_binaer"] = macro_f1_binaer
        zusammenfassung[version, modellname] = {
            "n": int(matrix_binaer.sum()),
            "accuracy": float(accuracy_binaer),
            "miou": miou_binaer
        }
        with (ausgabe / f"konfusionsmatrix_binaer_{modellname}.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as datei:
            writer = csv.writer(datei, delimiter=";")
            writer.writerow(["Referenz / Vorhersage"] + binaere_klassennamen)
            for name, zeile in zip(binaere_klassennamen, matrix_binaer):
                writer.writerow([name] + zeile.tolist())

        # Konfusionsmatrix: Zeilen = Referenz, Spalten = Vorhersage
        matrix = np.zeros((6, 6), dtype=int)
        np.add.at(
            matrix,
            (referenzen_gueltig, vorhersagen_gueltig),
            1
        )

        # Verwechslungen jeder Referenzklasse anzeigen
        for nummer, referenzklasse in enumerate(klassennamen):
            zeile = matrix[nummer]
            gesamt = zeile.sum()

            print(f"\nReferenzklasse: {referenzklasse} ({gesamt} Punkte)")

            if gesamt == 0:
                continue

            for vorhersageklasse, anzahl in zip(klassennamen, zeile):
                anteil = anzahl / gesamt
                print(
                    f"  → {vorhersageklasse}: "
                    f"{anzahl} ({anteil:.2%})"
                )

        # Recall pro Klasse
        for nummer, name in enumerate(klassennamen):
            richtig = matrix[nummer, nummer]
            gesamt = matrix[nummer].sum()

            if gesamt > 0:
                recall = richtig / gesamt
                print(f"Recall {name}: {recall:.2%}")
            else:
                print(f"Recall {name}: keine Referenzpunkte")

        # Precision pro Klasse
        for nummer, name in enumerate(klassennamen):
            richtig = matrix[nummer, nummer]
            vorhergesagt = matrix[:, nummer].sum()

            if vorhergesagt > 0:
                precision = richtig / vorhergesagt
                print(f"Precision {name}: {precision:.2%}")
            else:
                print(
                    f"Precision {name}: "
                    "nicht definiert, keine Vorhersagen"
                )

        # IoU pro Klasse
        iou_werte = []

        for nummer, name in enumerate(klassennamen):
            richtig = matrix[nummer, nummer]
            referenz_anzahl = matrix[nummer].sum()
            vorhersage_anzahl = matrix[:, nummer].sum()

            vereinigung = (
                referenz_anzahl + vorhersage_anzahl - richtig
            )

            if vereinigung > 0:
                iou = richtig / vereinigung
                iou_werte.append(iou)
                print(f"IoU {name}: {iou:.2%}")
            else:
                print(f"IoU {name}: nicht definiert")

        # F1 pro Klasse
        f1_werte = []

        for nummer, name in enumerate(klassennamen):
            richtig = matrix[nummer, nummer]
            referenz_anzahl = matrix[nummer].sum()
            vorhersage_anzahl = matrix[:, nummer].sum()

            nenner = referenz_anzahl + vorhersage_anzahl

            if nenner > 0:
                f1 = 2 * richtig / nenner
                f1_werte.append(f1)
                print(f"F1 {name}: {f1:.2%}")
            else:
                print(f"F1 {name}: nicht definiert")

        # Mittelwerte für das aktuelle Modell
        macro_f1 = np.mean(f1_werte)
        miou = np.mean(iou_werte)

        print(f"Diagnostischer Macro-F1 im 6x6-Schema: {macro_f1:.2%}")
        print(f"Diagnostische mIoU im 6x6-Schema: {miou:.2%}")

        print("Konfusionsmatrix:")
        print(matrix)
        print("Einträge in der Matrix:", matrix.sum())
        print("Richtig klassifiziert:", np.trace(matrix))

        # Eine eigene CSV-Datei pro Modell speichern
        with open(
            ausgabe / f"konfusionsmatrix_{modellname}.csv",
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as datei:
            writer = csv.writer(datei, delimiter=";")
            writer.writerow(["Referenz / Vorhersage"] + klassennamen)

            for name, zeile in zip(klassennamen, matrix):
                writer.writerow([name] + zeile.tolist())

    with open(
        ausgabe / "vergleich_binaer.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as datei:
        spalten = [
            "Version",
            "Modell",
            "Bewertete_Eintraege",
            "Klasse",
            "Accuracy_binaer",
            "Precision",
            "Recall",
            "F1",
            "IoU",
            "mIoU_binaer",
            "Macro_F1_binaer"
        ]

        writer = csv.DictWriter(datei, fieldnames=spalten, delimiter=";")
        writer.writeheader()
        writer.writerows(ergebnisse_binaer)

    print("Gespeicherte Ergebniszeilen:", len(ergebnisse_binaer))

# Direkter Vergleich der beiden Auswertungsstände, gleiche Modelle.
# Referenz UND Punktmenge haben sich geändert: kein isolierter Filtereffekt!
vergleich = []
for modell in sorted(vorhersage_signaturen):
    alt = zusammenfassung["v5_ohne_hoehenfilter", modell]
    neu = zusammenfassung["v7_bodennah", modell]
    vergleich.append({
        "Modell": modell,
        "Eintraege_v5": alt["n"],
        "Eintraege_v7": neu["n"],
        "Accuracy_v5_Prozent": 100 * alt["accuracy"],
        "Accuracy_v7_Prozent": 100 * neu["accuracy"],
        "Differenz_Accuracy_Prozentpunkte": 100 * (neu["accuracy"] - alt["accuracy"]),
        "mIoU_v5_Prozent": 100 * alt["miou"],
        "mIoU_v7_Prozent": 100 * neu["miou"],
        "Differenz_mIoU_Prozentpunkte": 100 * (neu["miou"] - alt["miou"]),
    })

with (ziel / "vergleich_v5_v7.csv").open("w", newline="", encoding="utf-8-sig") as datei:
    writer = csv.DictWriter(datei, fieldnames=list(vergleich[0]), delimiter=";")
    writer.writeheader()
    writer.writerows(vergleich)

(ziel / "HINWEISE.txt").write_text(
    "Gleiche gespeicherte Vorhersagen, unterschiedliche Referenzen und Punktmengen.\n"
    "v5: alle gültigen Referenzklassen ohne Höhenfilter.\n"
    "v7: Höhenfilter und Referenzausschlüsse bereits in labels=-1 enthalten.\n"
    "Es wird hier kein neuer Höhenfilter und keine Modellinferenz ausgeführt.\n"
    "Binär: Klassen 3/4 versiegelt; Klassen 0/1/2/5 unversiegelt.\n"
    "vergleich_binaer.csv: Kennzahlen 0..1, NaN bedeutet nicht definiert.\n"
    "vergleich_v5_v7.csv: Prozentwerte und Differenzen in Prozentpunkten.\n"
    "6x6-Kennzahlen nur diagnostisch: v7 hat keine Gebäude-/Baumkronenreferenzen;\n"
    "Fünfklassenmodelle können Kies nicht direkt vorhersagen.\n"
    "Sampling-Wiederholungen bleiben enthalten; Einträge sind keine Flächen.\n",
    encoding="utf-8"
)
print("\nABGESCHLOSSEN:", ziel)

