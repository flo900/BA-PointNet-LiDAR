#!/bin/bash
#SBATCH --job-name=download_lidar_so
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=12:00:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/download_lidar_so_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/download_lidar_so_%j.err
set -euo pipefail
TARGET=/cfs/earth/scratch/troxlflo/BA/data/raw/solothurn/SwissSURFACE3D
mkdir -p "$TARGET"
cd "$TARGET"
command -v wget >/dev/null
i=0
failed=0
while IFS= read -r url; do
    i=$((i+1))
    name=${url##*/}
    echo "Start $i/134 $name"
    if [[ -s "$name" && $(head -c4 "$name") == LASF ]]; then
        echo "Vorhanden $i/134 $name (nur Signatur geprüft)"
    elif [[ -e "$name" ]]; then
        echo "Bestehende Datei prüfen: $name" >&2
        failed=$((failed+1))
    elif wget -nv --continue --tries=5 --timeout=60 --waitretry=10 -O "$name.part" "$url" &&
         [[ $(head -c4 "$name.part") == LASF ]] && mv "$name.part" "$name"; then
        echo "Geladen $i/134 $name"
    else
        echo "Fehler $name" >&2
        failed=$((failed+1))
    fi
done <<'URLS'
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2553-1184/swisssurface3d_2024_2553-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2554-1184/swisssurface3d_2024_2554-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2554-1185/swisssurface3d_2024_2554-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2555-1184/swisssurface3d_2024_2555-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2555-1185/swisssurface3d_2024_2555-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2556-1184/swisssurface3d_2024_2556-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2556-1185/swisssurface3d_2024_2556-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2556-1186/swisssurface3d_2024_2556-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2557-1184/swisssurface3d_2024_2557-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2557-1185/swisssurface3d_2024_2557-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2557-1186/swisssurface3d_2024_2557-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2558-1184/swisssurface3d_2024_2558-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2558-1185/swisssurface3d_2024_2558-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2558-1186/swisssurface3d_2024_2558-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2558-1187/swisssurface3d_2024_2558-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2559-1184/swisssurface3d_2024_2559-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2559-1185/swisssurface3d_2024_2559-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2559-1186/swisssurface3d_2024_2559-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2559-1187/swisssurface3d_2024_2559-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2560-1184/swisssurface3d_2024_2560-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2560-1185/swisssurface3d_2024_2560-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2560-1186/swisssurface3d_2024_2560-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2560-1187/swisssurface3d_2024_2560-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2560-1188/swisssurface3d_2024_2560-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2561-1184/swisssurface3d_2024_2561-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2561-1185/swisssurface3d_2024_2561-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2561-1186/swisssurface3d_2024_2561-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2561-1187/swisssurface3d_2024_2561-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2561-1188/swisssurface3d_2024_2561-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2561-1189/swisssurface3d_2024_2561-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2562-1184/swisssurface3d_2024_2562-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2562-1185/swisssurface3d_2024_2562-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2562-1186/swisssurface3d_2024_2562-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2562-1187/swisssurface3d_2024_2562-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2562-1188/swisssurface3d_2024_2562-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2562-1189/swisssurface3d_2024_2562-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2563-1184/swisssurface3d_2024_2563-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2563-1185/swisssurface3d_2024_2563-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2563-1186/swisssurface3d_2024_2563-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2563-1187/swisssurface3d_2024_2563-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2563-1188/swisssurface3d_2024_2563-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2563-1189/swisssurface3d_2024_2563-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2563-1190/swisssurface3d_2024_2563-1190_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2564-1184/swisssurface3d_2024_2564-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2564-1185/swisssurface3d_2024_2564-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2564-1186/swisssurface3d_2024_2564-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2564-1187/swisssurface3d_2024_2564-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2564-1188/swisssurface3d_2024_2564-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2564-1189/swisssurface3d_2024_2564-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2564-1190/swisssurface3d_2024_2564-1190_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2565-1184/swisssurface3d_2024_2565-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2565-1185/swisssurface3d_2024_2565-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2565-1186/swisssurface3d_2024_2565-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2565-1187/swisssurface3d_2024_2565-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2565-1188/swisssurface3d_2024_2565-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2565-1189/swisssurface3d_2024_2565-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2565-1190/swisssurface3d_2024_2565-1190_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2566-1184/swisssurface3d_2024_2566-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2566-1185/swisssurface3d_2024_2566-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2566-1186/swisssurface3d_2024_2566-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2566-1187/swisssurface3d_2024_2566-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2566-1188/swisssurface3d_2024_2566-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2566-1189/swisssurface3d_2024_2566-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2566-1190/swisssurface3d_2024_2566-1190_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2567-1184/swisssurface3d_2024_2567-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2567-1185/swisssurface3d_2024_2567-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2567-1186/swisssurface3d_2024_2567-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2567-1187/swisssurface3d_2024_2567-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2567-1188/swisssurface3d_2024_2567-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2567-1189/swisssurface3d_2024_2567-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2567-1190/swisssurface3d_2024_2567-1190_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2568-1184/swisssurface3d_2024_2568-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2568-1185/swisssurface3d_2024_2568-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2568-1186/swisssurface3d_2024_2568-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2568-1187/swisssurface3d_2024_2568-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2568-1188/swisssurface3d_2024_2568-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2568-1189/swisssurface3d_2024_2568-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2568-1190/swisssurface3d_2024_2568-1190_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2568-1191/swisssurface3d_2024_2568-1191_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2569-1184/swisssurface3d_2024_2569-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2569-1185/swisssurface3d_2024_2569-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2569-1186/swisssurface3d_2024_2569-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2569-1187/swisssurface3d_2024_2569-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2569-1188/swisssurface3d_2024_2569-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2569-1189/swisssurface3d_2024_2569-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2569-1190/swisssurface3d_2024_2569-1190_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2569-1191/swisssurface3d_2024_2569-1191_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2570-1184/swisssurface3d_2024_2570-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2570-1185/swisssurface3d_2024_2570-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2570-1186/swisssurface3d_2024_2570-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2570-1187/swisssurface3d_2024_2570-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2570-1188/swisssurface3d_2024_2570-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2570-1189/swisssurface3d_2024_2570-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2570-1190/swisssurface3d_2024_2570-1190_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2024_2570-1191/swisssurface3d_2024_2570-1191_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2551-1184/swisssurface3d_2025_2551-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2551-1185/swisssurface3d_2025_2551-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2551-1186/swisssurface3d_2025_2551-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2551-1187/swisssurface3d_2025_2551-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2552-1184/swisssurface3d_2025_2552-1184_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2552-1185/swisssurface3d_2025_2552-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2552-1186/swisssurface3d_2025_2552-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2552-1187/swisssurface3d_2025_2552-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2553-1185/swisssurface3d_2025_2553-1185_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2553-1186/swisssurface3d_2025_2553-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2553-1187/swisssurface3d_2025_2553-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2553-1188/swisssurface3d_2025_2553-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2554-1186/swisssurface3d_2025_2554-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2554-1187/swisssurface3d_2025_2554-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2554-1188/swisssurface3d_2025_2554-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2554-1189/swisssurface3d_2025_2554-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2555-1186/swisssurface3d_2025_2555-1186_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2555-1187/swisssurface3d_2025_2555-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2555-1188/swisssurface3d_2025_2555-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2555-1189/swisssurface3d_2025_2555-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2555-1190/swisssurface3d_2025_2555-1190_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2556-1187/swisssurface3d_2025_2556-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2556-1188/swisssurface3d_2025_2556-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2556-1189/swisssurface3d_2025_2556-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2556-1190/swisssurface3d_2025_2556-1190_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2557-1187/swisssurface3d_2025_2557-1187_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2557-1188/swisssurface3d_2025_2557-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2557-1189/swisssurface3d_2025_2557-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2557-1190/swisssurface3d_2025_2557-1190_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2558-1188/swisssurface3d_2025_2558-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2558-1189/swisssurface3d_2025_2558-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2558-1190/swisssurface3d_2025_2558-1190_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2559-1188/swisssurface3d_2025_2559-1188_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2559-1189/swisssurface3d_2025_2559-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2559-1190/swisssurface3d_2025_2559-1190_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2560-1189/swisssurface3d_2025_2560-1189_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2560-1190/swisssurface3d_2025_2560-1190_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2561-1190/swisssurface3d_2025_2561-1190_2056_5728.copc.laz
https://data.geo.admin.ch/ch.swisstopo.swisssurface3d/swisssurface3d_2025_2562-1190/swisssurface3d_2025_2562-1190_2056_5728.copc.laz
URLS
echo "Bearbeitet $i/134, Fehler $failed"
[[ $i == 134 && $failed == 0 ]] || exit 1
echo "COMPLETE: 134 Dateien vorhanden. Punktdaten noch nicht vollständig geprüft."
