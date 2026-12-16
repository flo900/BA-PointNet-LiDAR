#!/bin/bash
#SBATCH --job-name=download_rgb_2023
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=12:00:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/download_rgb_2023_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/download_rgb_2023_%j.err
set -euo pipefail
TARGET=/cfs/earth/scratch/troxlflo/BA/data/raw/solothurn/SwissimageRGB
LIST="$TARGET/swissimage_rgb_downloadlinks_2023.csv"
test -s "$LIST" || { echo "Downloadliste fehlt: $LIST"; exit 1; }
command -v wget >/dev/null || { echo 'wget nicht verfügbar'; exit 1; }
echo "Downloadstart: $(date -Is)"
echo "Ziel: $TARGET"
echo '133 eindeutige Links; RGB-Orthofotos 2023, 10 cm, EPSG:2056 laut Dateinamen.'
sha256sum "$LIST"
wget --continue --tries=5 --timeout=60 --waitretry=10 \
  --progress=dot:giga \
  --input-file="$LIST" --directory-prefix="$TARGET" 2>&1
echo "COMPLETE: Downloadliste erfolgreich abgearbeitet; $TARGET"
echo 'Rastereigenschaften und räumliche Abdeckung werden anschliessend geprüft.'
