# Paralleles Preprocessing für Solothurn

Ordner workflow_parallel/ im Repository neben workflow/ hochladen. Alle sbatch-Befehle im Repository ~/BA/Projektarbeit-2 ausführen. Die aktiven Jobs verwenden weiterhin ihren bisherigen Programmstand.

## Vergleichspilot

    sbatch workflow_parallel/jobs/preprocessing_job.sh workflow_parallel/configs/solothurn.yaml

Sobald der ursprüngliche Pilot 1440071 abgeschlossen ist, kann der neue Pilot dessen 32 NPZ-Dateien vergleichen. Bei noch laufendem Original --dependency=afterok:1440071 zwischen sbatch und Skript einfügen. Im Erfolgsfall steht im Log /cfs/earth/scratch/troxlflo/BA/logs/ba_prep_JOBID.out der Wert identical_reference_tiles 32 und anschliessend COMPLETE. Zeitvergleich ohne Wartezeit in der Queue:

    sacct -X -j 1440071,NEUE_JOBID --format=JobID,State,Elapsed,Start,End

## Gesamtlauf

Nach erfolgreichem Pilot ausführen:

    sbatch --array=0-407%16 workflow_parallel/jobs/preprocessing_job.sh workflow_parallel/configs/solothurn.yaml full so_v1

Der Batchname so_v1 verbindet alle Teiljobs und Wiederholungen. 102 Kilometerzellen mal vier Teiljobs mit je 25 Chunks ergeben 408 Tasks. Ein Task umfasst bis zu 400 Tiles. Slurm startet bis zu 16 Tasks gleichzeitig, jeder beantragt zwei CPUs und 16 GB RAM. Auslastung, persönliches Kontingent und Durchsatz auf Scratch bestimmen die erreichbare Parallelität. Zur Begrenzung der I/O-Last kann %16 auf %8 reduziert werden. Bei einer Ablehnung wegen der Anzahl eingereichter Jobs sind getrennte Teilarrays mit demselben Batchnamen möglich, z.B. 0-99%16, 100-199%16, 200-299%16, 300-407%16. Parallel laufende Teilarrays haben jeweils ihr eigenes Limit.

Ausgabe unter /cfs/earth/scratch/troxlflo/BA/data/processed/solothurn_parallel_full_so_v1/KACHEL_partN/. Je Teil gibt es tiles.csv, chunks.csv und data/ mit den fertigen Tile-NPZ, sofern Quelldaten vorhanden sind. Bei fehlender 1-km-Quelle dokumentiert result.json die Zahl der fehlenden Tiles. Zusammengehörige Dateien über Tile-Ursprung und Chunk-ID zuordnen. Für eine spätere Inferenz alle fertiggestellten Teilverzeichnisse berücksichtigen.

## Status und Wiederaufnahme

    squeue -j ARRAYJOBID
    sacct -X -j ARRAYJOBID --format=JobID,State,Elapsed,ExitCode
    /cfs/earth/scratch/troxlflo/.conda/envs/ba_lidar/bin/python workflow_parallel/scripts/summary.py /cfs/earth/scratch/troxlflo/BA/data/processed/solothurn_parallel_full_so_v1 workflow_parallel/configs/solothurn.yaml

Die Zusammenfassung listet IDs ohne fertigen Teilbericht. Während der Verarbeitung zählen dazu auch laufende oder wartende Tasks. Nach Ende des Arrays nur die fehlenden IDs erneut einreichen, beispielsweise:

    sbatch --array=7,31%2 workflow_parallel/jobs/preprocessing_job.sh workflow_parallel/configs/solothurn.yaml full so_v1

Ein fertiger Task wird nach Prüfung der Konfiguration und Code-Prüfsummen übersprungen. Neue Tasks arbeiten zunächst in temporären Teilverzeichnissen und veröffentlichen das Ergebnis erst nach allen Prüfungen. Ein abgebrochener Task kann temporäre Daten hinterlassen. Nach Code- oder Konfigurationsänderungen einen neuen Batchnamen verwenden.

## Methodik und Laufzeit

Je 100-m-Chunk liest das Programm ein natives, maskiertes NIR-Rasterfenster aus dem VRT in den Arbeitsspeicher. Alle zugehörigen XY nutzen dieselben globalen Pixelkoordinaten und dieselbe Gültigkeitsmaske wie bisher. Der direkte Einzelpixel-Kontrollabruf erfolgt für NIR einmal je belegtem Chunk, für RGB wie bisher 17-mal pro Tile. Der Pilot vergleicht zusätzlich alle gespeicherten Arrays mit der ersten Solothurn-Version, einschliesslich der NIR-Rohwerte. Das Sampling, die Merkmalsreihenfolge und die Skalierungen entsprechen dem bisherigen Workflow. Die Südkante, Punkte ohne genügend Bodenreferenz und zu kleine Tiles werden wie in der bisherigen Solothurn-Konfiguration behandelt.

Nach dem Pilot ergeben dessen Laufzeit in Minuten mal 155173 / 32 / 16 / 60 eine grobe Schätzung der idealen Stunden für den Gesamtlauf bei 16 aktiven Jobs. Warteschlange, gemeinsame I/O-Bandbreite und unterschiedliche Punktdichten können die Zeit verlängern.

Lokale Tests im Ordner workflow_parallel/ mit PYTHONPATH=scripts python tests/test_flow.py sowie test_images.py und test_lidar.py. Der COPC-Zugriff ist im lokalen Test simuliert.
