"""AV-Kategorien der drei Modelle als lesbare CSV vergleichen.

Nur Python-Standardbibliothek; keine neuen Pakete, kein Training.
Eingabe ist die bereits berechnete av_kategorien_binaer.csv.
Raten der Eingabe sind 0–1; Prozentausgaben verwenden Dezimalkomma.
"""
import argparse
import csv
import math
from pathlib import Path

MODELLE = {
    'LiDAR': 'train_split_B_b24_1065610',
    'RGB': 'rgb_search_v1_1077691_5',
    'RGB_NIR': 'paired_gravel_v2_1147219_1',
}

def prozent(wert):
    return f'{100 * wert:.2f}'.replace('.', ',')

def auswerten(eingabe, ausgabe):
    with eingabe.open(newline='', encoding='utf-8-sig') as datei:
        daten = list(csv.DictReader(datei, delimiter=';'))

    gruppen = {}
    gesamtfehler = {modell: 0 for modell in MODELLE}
    gesamtanzahl = {modell: 0 for modell in MODELLE}
    for zeile in daten:
        if zeile['model'] not in MODELLE.values():
            continue
        modell = next(name for name, lauf in MODELLE.items() if lauf == zeile['model'])
        art = int(zeile['Art'])
        anzahl = int(zeile['n'])
        falsch_versiegelt = int(zeile['false_sealed'])
        falsch_unversiegelt = int(zeile['false_unsealed'])
        fehler = falsch_versiegelt + falsch_unversiegelt
        assert anzahl > 0 and 0 <= fehler <= anzahl
        assert math.isclose(float(zeile['accuracy']), 1 - fehler / anzahl, abs_tol=1e-12)
        gruppe = gruppen.setdefault(art, {})
        assert modell not in gruppe, 'Doppelte Modell-/Kategoriezeile'
        gruppe[modell] = zeile
        gesamtfehler[modell] += fehler
        gesamtanzahl[modell] += anzahl

    assert gruppen, 'Keine passenden Ergebnisse gefunden'
    assert set(gesamtanzahl.values()) == {302790}, 'Unerwartete Referenzmenge'
    ergebnisse = []
    for art, gruppe in sorted(gruppen.items()):
        assert set(gruppe) == set(MODELLE), 'Modell fehlt in einer Kategorie'
        basis = gruppe['LiDAR']
        for zeile in gruppe.values():
            for feld in ['Art_TXT', 'n', 'tiles', 'sealed_reference', 'unsealed_reference']:
                assert zeile[feld] == basis[feld], 'Referenzen unterscheiden sich: ' + feld
        ergebnis = {
            'AV_Code': art,
            'AV_Kategorie': basis['Art_TXT'],
            'Bewertete_Eintraege': int(basis['n']),
            'Anzahl_Testtiles': int(basis['tiles']),
            'Referenz_versiegelt': int(basis['sealed_reference']),
            'Referenz_unversiegelt': int(basis['unsealed_reference']),
            'Hinweis': 'Ohne AV-Zuordnung' if art < 0 else (
                'Wenige Tiles/Eintraege' if int(basis['tiles']) < 3 or int(basis['n']) < 100 else ''),
        }
        accuracies = {}
        for modell, zeile in gruppe.items():
            n = int(zeile['n'])
            fv = int(zeile['false_sealed'])
            fu = int(zeile['false_unsealed'])
            fehler = fv + fu
            accuracy = 1 - fehler / n
            accuracies[modell] = accuracy
            ergebnis[modell + '_Accuracy_Prozent'] = prozent(accuracy)
            ergebnis[modell + '_Fehleranteil_Prozent'] = prozent(fehler / n)
            ergebnis[modell + '_Fehler_Anzahl'] = fehler
            ergebnis[modell + '_Falsch_versiegelt'] = fv
            ergebnis[modell + '_Falsch_unversiegelt'] = fu
            ergebnis[modell + '_Anteil_an_allen_Modellfehlern_Prozent'] = prozent(fehler / gesamtfehler[modell]) if gesamtfehler[modell] else ''
        # Differenz zweier Prozentwerte = Prozentpunkte, nicht relative Prozent.
        ergebnis['RGB_minus_LiDAR_Prozentpunkte'] = prozent(accuracies['RGB'] - accuracies['LiDAR'])
        ergebnis['RGB_NIR_minus_RGB_Prozentpunkte'] = prozent(accuracies['RGB_NIR'] - accuracies['RGB'])
        ergebnisse.append(ergebnis)

    # Neue Datei; vorhandene Auswertung nicht ueberschreiben.
    with ausgabe.open('x', newline='', encoding='utf-8-sig') as datei:
        writer = csv.DictWriter(datei, fieldnames=list(ergebnisse[0]), delimiter=';')
        writer.writeheader()
        writer.writerows(ergebnisse)
    print(f'Gespeichert: {ausgabe}')
    print(f'{len(ergebnisse)} Kategorien/Sondergruppen; je Modell 302790 bewertete Eintraege.')
    for modell in MODELLE:
        accuracy = 1 - gesamtfehler[modell] / gesamtanzahl[modell]
        print(f'{modell}: {prozent(accuracy)} % Accuracy, {gesamtfehler[modell]} Fehler')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ordner', type=Path, default=Path('/cfs/earth/scratch/troxlflo/BA/data/qa/av_categories_v1_1310396'))
    args = parser.parse_args()
    auswerten(args.ordner / 'av_kategorien_binaer.csv', args.ordner / 'vergleich_av_kategorien.csv')
