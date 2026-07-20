# Runbook — CBCT-Pulpasegmentierung mit TIPs (Colab)

**Framework:** [TaoZhong11/TIPs](https://github.com/TaoZhong11/TIPs) · Zhong T, Ning Y, Wu X, Ye L, Li C, Zhang Y, Du Y. *Artificial Intelligence in Medicine* 2025;169:103247. DOI: 10.1016/j.artmed.2025.103247
**Notebook:** `notebooks/TIPs_pulp_segmentation_colab.ipynb`
**Lizenz:** Wrapper MIT · TIPs Apache-2.0 (siehe `NOTICE`)

---

## Ordnerstruktur in Google Drive

```
MyDrive/
├── TIPs_CBCT/
│   ├── DICOM/          ← DICOM-Input (flach: 000.dcm, 001.dcm, …), ein Fall
│   └── Ergebnisse/     ← NIfTI-Masken nach der Inferenz
└── TIPs_weights/       ← Weights-Backup (~500 MB, nach Erstlauf automatisch)
```

## Ablauf für einen neuen Fall

1. Notebook in Colab öffnen
2. `Laufzeit → Laufzeittyp ändern → T4 GPU`
3. **Cell 0:** `CASE_ID` setzen; `TIPS_COMMIT` und `WEIGHTS_SHA256` müssen einmalig eingetragen sein
4. **Cell 1** ausführen → Drive-Auth bestätigen (~30 s)
5. **Cell 2** ausführen (~5 s) → Environment-Report; Werte fürs Manuskript notieren
6. **Cell 3** ausführen → 60–90 min bei neuer VM, danach ~10 s
7. DICOM-Serie nach `MyDrive/TIPs_CBCT/DICOM/` legen — **alte Dateien vorher entfernen**
8. **Cell 4** ausführen (~30 s aus Drive-Cache, ~3 min beim Erstlauf)
9. **Cell 5** ausführen (~10–20 min)
10. Ergebnisse in `MyDrive/TIPs_CBCT/Ergebnisse/`

Zweiter Fall in derselben Session: NIfTI-Cache leeren, dann nur Cell 5 erneut:

```python
!rm -f /content/TIPs/input/*.nii /content/TIPs/input/*.nii.gz
```

## Zeitbedarf

| Schritt | Dauer |
|---|---|
| Cell 3 — mamba_ssm CUDA-Build | **60–90 min pro neuer VM** |
| Cell 4 — Weights aus Drive | ~30 s |
| Cell 5 — DICOM→NIfTI + Inferenz (3 Pässe) | ~10–20 min |
| Zweiter Fall, gleiche Session | ~15–25 min |

Der Build fällt bei **jeder** neuen VM an — Colabs pip-Cache überlebt das Sessionende nicht. Ab etwa fünf Fällen lohnt ein Image-Snapshot mit vorgebautem `mamba_ssm` auf einem GPU-Anbieter mit persistentem Storage.

## Ergebnisse verstehen

### Zwischenschritte — nicht relevant

| Datei | Inhalt |
|---|---|
| `_resample_teeth_input_*_0000/0001.nii.gz` | resampelter Roh-CBCT, Input Zahn-Pässe |
| `_resample_pulps_input_*_0000/0001.nii.gz` | resampelter Input Pulpen-Pass |

Diese werden vom Notebook nicht mehr nach Drive kopiert.

### Ergebnisse — diese vier

| Datei | Inhalt | Pass |
|---|---|---|
| `_resample_teeth_binary_*.nii.gz` | binäre Zahnmaske | 1 |
| `_resample_teeth_instance_*.nii.gz` | jeder Zahn einzeln, FDI-Nummerierung | 2 |
| `_resample_pulps_segmentation_*.nii.gz` | binäre Pulpamaske, ohne Zahnzuordnung | 3 |
| `_resample_pulps_instance_*.nii.gz` | Pulpa pro Zahn, der Zahn-ID zugeordnet | 3 |

Für Volumina über alle Zähne reichen die `_binary`/`_segmentation`-Varianten. Für die Zahn-für-Zahn-Analyse (z. B. „Pulpa von 16") braucht man die `_instance`-Varianten.

### In 3D Slicer laden

1. `File → Add Data` → die vier Ergebnisdateien wählen
2. Im Importdialog Typ **Segmentation** wählen (nicht Volume)
3. Für die Zuordnung: `_teeth_instance` und `_pulps_instance` übereinanderlegen — die Label-IDs korrespondieren

## Wichtige Hinweise

**Auflösung.** TIPs resampelt jedes Volumen intern auf 0,3 mm isotrop. Das ist Teil des publizierten Modells und gilt unabhängig von der Akquisitionsauflösung. Ein hochaufgelöstes Protokoll (z. B. 90 µm bei kleinem FOV) verliert diesen Vorteil vor der Inferenz vollständig. Das gehört in die Limitations.

**Environment-Drift.** TIPs spezifiziert Ubuntu 20.04 / CUDA 11.8 / Python 3.10 / PyTorch 2.0.1. Colab liefert Python 3.12 / PyTorch 2.x / CUDA 12–13. Die vier Patches stellen die Lauffähigkeit her, garantieren aber keine bitgenaue Identität. Wer exakte Äquivalenz belegen muss: einen Fall auf dem spezifizierten Stack rechnen und Dice vergleichen.

**DSGVO.** Colab läuft auf US-Infrastruktur. Keine identifizierbaren Patientendaten ohne Rechtsgrundlage für die Übermittlung.

## Troubleshooting

| Problem | Lösung |
|---|---|
| GPU-Verbindung während Cell 3 verloren | RAM-Overflow beim CUDA-Compile. `MAX_JOBS=1` beibehalten, nie erhöhen; Cell 3 unverändert erneut ausführen — abgeschlossene Schritte werden übersprungen |
| `cannot import name '_center' from numpy._core.umath` | numpy wurde vor dem Build importiert. Laufzeit neu starten, Zellen der Reihe nach |
| `ModuleNotFoundError: No module named 'mamba_ssm'` | Build unvollständig — Output von Cell 3 prüfen |
| `FileFinder has no attribute find_module` | Patch 4 nicht angewendet — Cell 3 erneut |
| `weights_only load failed` | Patch 1 nicht angewendet — Cell 3 erneut |
| `nnUNet_results = 'nnResults/'` (relativ) | Patch 2 nicht angewendet — Cell 3 erneut |
| `There are 0 cases that I would like to predict` | Alte Predictions im Weg; Cell 5 Schritt 3 leert sie |
| Cell 4 hängt bei `[y]es [n]o [A]ll [N]one` | `unzip -oq` statt `-q`; in Cell 4 bereits gesetzt |
| Cell 5 scheint minutenlang zu hängen | Bei stark JPEG-komprimierten Serien normal. Timeouts (600 s dcm2niix, 1800 s Inferenz) brechen einen echten Hänger kontrolliert ab |
| Colab-GPU-Limit erschöpft | Warten oder Pay-As-You-Go |
