# Read-only Checkpointprüfung – 53 Modelle

Die drei Dateien .py, .sh und .json nach /net/home/troxlflo/BA/Projektarbeit-2/scripts/ kopieren.
Dann im Repository ausführen:

    sbatch scripts/pruefe_modell_checkpoints_v1_job.sh

Keine Installation notwendig. Bestehende ba_pointnet-Umgebung; CPU-Ladevorgang, keine GPU angefordert. CUDA-Module aus vorhandenem setup_env.sh werden für die bestehende PointNet2-Erweiterung weiterhin geladen. Benötigt keinen Forward-Pass.

Geprüft werden: best_checkpoint.pth, ausgewählte Epoche, gespeicherte Konfiguration und Original-Konfigurationshash, vorhandene historische Checkpointhashes, striktes Laden in PointNet2AerialSSG mit passender Eingabe-/Klassenanzahl sowie vorhandene Overlay-/NIR-Metadatenhashes. Keine Trainings-/Punktarrays oder Testdaten werden geladen. Alle Checkpoints werden nacheinander auf CPU eingelesen. Ausgaben ausschliesslich in einem neuen QA-Ordner.

Logs: /cfs/earth/scratch/troxlflo/BA/logs/checkpoint_audit_v1_JOBID.out und .err
Bericht: /cfs/earth/scratch/troxlflo/BA/data/qa/checkpoint_audit_v1_JOBID/checkpoint_report.json
JOBID durch erhaltene Jobnummer ersetzen. Bericht nach Abschluss hier hochladen; grosse Checkpoints bleiben auf Cluster.

Exitcode 2 bedeutet, dass mindestens ein Lauf eine Abweichung hat; der Gesamtbericht wurde trotzdem geschrieben. Import-/Umgebungsfehler werden separat gemeldet. Vorher nie aufgrund eines Prüfhinweises Dateien überschreiben. Fehlender completion.json-Nachweis bleibt ein separater Laufstatus; erfolgreiches Laden beweist keinen Trainingsabschluss.

Der aktuelle hochgeladene Modellcode ist per Hash fixiert. Er kann strikte Gewichtskompatibilität bestätigen; das beweist allein keine historische Identität aller Forward-Regeln. Quellcodesnapshots gehören weiterhin zum Provenienzabgleich.

Lokal geprüft: Python-/Shell-Syntax und simulierte Fälle gültig, falsche Epoche, falscher Gewichtshash, fehlende Datei. Keine echten Checkpoints lokal vorhanden; echte CPU-/PointNet2-Kompatibilität erst auf Cluster geprüft. Keine Inferenz oder Training ausgeführt.

Archivgrösse des eingelesenen modell_code.tar.gz entstand überwiegend durch mitgelieferte kompilierte .so/.o-Dateien; das Prüf-Paket enthält diese nicht.

## Korrektur v2
Job 1168431: Alle 53 Gewichte strikt geladen, Epochen und Konfigurationen stimmig; 29 Fehler durch falschen Dateinamen der Overlay-Metadaten im Prüfer. Korrigiert auf overlay_metadata.json; NIR bleibt metadata.json. Die drei Dateien ersetzen und denselben sbatch-Befehl erneut verwenden. Keine Änderung von Modellen/Referenzdaten.
