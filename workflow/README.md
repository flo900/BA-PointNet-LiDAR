# Gebietsübergreifendes Preprocessing für PointNet++

Den gesamten Ordner workflow/ neben scripts/ und configs/ ins Repository kopieren. Die bisherigen Dateien bleiben bestehen. Auf dem ZHAW-Cluster alle folgenden Befehle aus ~/BA/Projektarbeit-2 ausführen. Das Jobskript nutzt scripts/setup_env.sh sowie ba_lidar und ba_rgb. Die beiden Python-Umgebungen bleiben getrennt. Beim Transfer auf einen anderen Cluster die SLURM-Direktiven und Umgebungspfade in jobs/preprocessing_job.sh anpassen.

## 1. Referenzlauf Wädenswil

    sbatch workflow/jobs/preprocessing_job.sh workflow/configs/waedenswil.yaml

Standardmodus ist pilot. Chunks 42 und 43 der Kachel 2691-1232 werden aus den Rohdaten neu berechnet. Die dekomprimierten Arrays aller NPZ-Dateien müssen mit Job 1439359 nach Datentyp, Form und Bytes übereinstimmen. Die Referenz muss dazu auf Scratch liegen. Bei einem anderen Referenzlauf den Pfad anpassen. Ohne pilot.reference entfällt dieser Vergleich.

    tail -f /cfs/earth/scratch/troxlflo/BA/logs/ba_prep_JOBID.out
    tail -n 30 /cfs/earth/scratch/troxlflo/BA/logs/ba_prep_JOBID.err

JOBID ersetzen. Erfolg erfordert COMPLETE und identical_reference_tiles 32. Das belegt die Reproduzierbarkeit des neuen Piloten auf diesem Ausschnitt. Die frühere Wädenswiler Trainingsauswahl hängt zusätzlich von vorhandenen Labels ab.

## 2. Pilot im neuen Gebiet

    sbatch workflow/jobs/preprocessing_job.sh workflow/configs/solothurn.yaml

Die Kachel 2561-1187 wurde anhand der Downloadliste ausgewählt. Chunks 42 und 43 sind ein technischer Test und keine Festlegung der manuellen Testflächen. Der Pilot kann unabhängig vom QA-Job laufen. Vor dem Gesamtlauf die Kacheln am Rand und fehlende Bodenreferenzen prüfen. Die drei nicht gelisteten km-Zellen sind als Lücken dokumentiert. Ihre Ursache ist ungeklärt.

## 3. Gesamtlauf erst nach Prüfung der Pilotberichte und der QA

    sbatch --array=0-101%4 workflow/jobs/preprocessing_job.sh workflow/configs/solothurn.yaml full

Für Wädenswil wären es 0-3%4. Pro km-Zelle ein Task, maximal vier gleichzeitig. Für andere rechteckige, an vollen Kilometern ausgerichtete LV95-Gebiete die YAML kopieren und die Arraygrenze auf Anzahl km-Zellen minus eins setzen. Die Dateien aller zur Höhenberechnung verfügbaren Nachbarkacheln im selben LiDAR-Ordner belassen. Die QA gehört zu einem eigenen vorgelagerten Job. Bei gesetztem qa_report prüft der Gesamtlauf die gelisteten Fehler, die Kachelzahl, Lücken, Konfiguration und Warnfelder. Das ist kein Dateihashvergleich. Die früheren Skripte in configs/ und scripts/ bleiben unberührt.

Nach Abschluss aller Tasks mit aktiviertem ba_lidar aus dem Repository ausführen und ARRAYJOBID ersetzen.

    python workflow/scripts/summary.py /cfs/earth/scratch/troxlflo/BA/data/processed/solothurn_full_ARRAYJOBID

Die Zusammenfassung prüft die Vollständigkeit der Taskberichte und die Übereinstimmung der Code- und Konfigurationsprüfsummen. Ein einzelnes COMPLETE im Array betrifft nur die jeweilige Kachel. Ein neuer Job erzeugt einen neuen Ausgabeordner.

## Daten und Grenzen

Ausgabe unter output_root/NAME_MODUS_JOBID/KACHEL/. result.json ist der Abschlussbericht. Bei vorhandener Quelle dokumentieren chunks.csv und tiles.csv auch Lücken. data/ enthält pro gesampeltem Tile eine komprimierte NPZ und den Bildbericht. Dessen source ist ein temporäres LiDAR-Verzeichnis, das nach der Bildzuweisung entfernt wird. Nur Kacheln mit result.json weiterverwenden. Die Eingangsdaten werden nur gelesen.

Die festen Modellparameter sind 100 m Chunks, 25 m Puffer, acht nächste LAS-2-Bodenpunkte mit inverser Distanzgewichtung und 0,01 m Mindestdistanz. Alle verfügbaren Nachbarkacheln werden einbezogen, fehlende Nachbarn protokolliert. Unter acht Bodenpunkten im Pufferfenster entfällt das Sampling. Die Zielpunkte umfassen LAS 2, 3, 6, 9, 17 und 26, unabhängig von Trainingslabels. Es gibt keinen 0,5-m-Filter vor der Inferenz. Für das zugeschnittene VRT im neuen Gebiet werden Punkte exakt auf der südlichen Aussenkante vor dem Sampling gezählt und ausgeschlossen, da kein Rasterpixel sie enthält. Die Bodenreferenz bleibt davon unberührt. Sonstige Rasterlücken lösen einen Fehler aus.

Pro 25-m-Tile mit mindestens 4000 geeigneten Punkten werden 16384 Einträge ausgewählt. Der Zufallsstrom hängt von Seed und Tile-Ursprung ab. repeated und unsampled in tiles.csv dokumentieren Wiederholungen und Auslassungen. Eine Vorhersage für jeden Originalpunkt würde eine zusätzliche Strategie erfordern. source_indices bezeichnet die Zeile im gefilterten Chunk vor dem Ausschluss der Südkante. las_class ist der ursprüngliche LAS-Code.

features hat 16384 Zeilen und zehn Spalten. Die ersten sieben enthalten lokales X und Y, Höhe über Grund, Intensität, Echonummer, Echoanzahl und Scanwinkel. Die letzten drei sind RGB/255 aus den einzelnen 8-Bit-Kacheln. nir enthält Band 1 der RS-Quelle als separates uint16-Array in derselben NPZ. Der Modellaufruf muss NIR durch 5913 dividieren und die checkpoint-spezifische LiDAR-Normalisierung anwenden. Zuordnung über XY ohne Sichtbarkeitsprüfung. Kein Training, keine Inferenz und keine Bewertung in diesem Paket.

## Lokale Tests

In einer gemeinsamen Testumgebung mit numpy, scipy, laspy, lazrs, pyyaml und rasterio im Ordner workflow/ ausführen.

    PYTHONPATH=scripts python tests/test_lidar.py
    PYTHONPATH=scripts python tests/test_images.py
    PYTHONPATH=scripts python tests/test_flow.py

Die Tests simulieren den COPC-Zugriff und verwenden künstliche Raster. Sie ersetzen den Test auf dem Cluster nicht.
