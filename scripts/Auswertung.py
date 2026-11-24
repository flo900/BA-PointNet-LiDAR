from pathlib import Path
import numpy as np
import csv

# Ordner mit den gespeicherten Vorhersagen
ordner = Path(
    "/cfs/earth/scratch/troxlflo/BA/data/qa/manual_rescore_v5_1181190"
)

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

    with np.load(dateipfad) as daten:
        vorhersagen = daten["predictions"]
        referenzen = daten["labels"]

    # Nur Punkte mit gültiger manueller Referenz auswählen
    gueltig = referenzen >= 0
    referenzen_gueltig = referenzen[gueltig]
    vorhersagen_gueltig = vorhersagen[gueltig]

    # Accuracy gegen die sechs Referenzklassen
    richtig = vorhersagen_gueltig == referenzen_gueltig
    accuracy = richtig.mean()
    print(f"Accuracy gegen sechs Referenzklassen: {accuracy:.2%}")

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
            "Modell": modellname,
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

    print(f"Macro-F1 gegen sechs Referenzklassen: {macro_f1:.2%}")
    print(f"mIoU gegen sechs Referenzklassen: {miou:.2%}")

    print("Konfusionsmatrix:")
    print(matrix)
    print("Einträge in der Matrix:", matrix.sum())
    print("Richtig klassifiziert:", np.trace(matrix))

    # Eine eigene CSV-Datei pro Modell speichern
    with open(
        f"konfusionsmatrix_{modellname}.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as datei:
        writer = csv.writer(datei, delimiter=";")
        writer.writerow(["Referenz / Vorhersage"] + klassennamen)

        for name, zeile in zip(klassennamen, matrix):
            writer.writerow([name] + zeile.tolist())

with open(
    "vergleich_binaer.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as datei:
    spalten = [
        "Modell",
        "Klasse",
        "Accuracy_binaer",
        "Precision",
        "Recall",
        "F1",
        "IoU"
    ]

    writer = csv.DictWriter(datei, fieldnames=spalten, delimiter=";")
    writer.writeheader()
    writer.writerows(ergebnisse_binaer)

print("Gespeicherte Ergebniszeilen:", len(ergebnisse_binaer))
