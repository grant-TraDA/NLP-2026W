# J4 headline bounding box annotation

The sample contains up to 30 newspaper front pages, with 10 each from the interwar period, the German occupation, and the Polish People's Republic (PRL). The contemporary collection contains web headlines, so this scan-based evaluation covers the three historical periods.

## Team data package

If you have `paczka_a07_labelstudio.zip`, extract the contents of its `labelstudio/` directory directly into `data/labelstudio/`. A07 contains 30 unmarked scans, blank tasks, the labeling interface configuration, and the detector's predictions in CSV. Use these files together to preserve the original sample and predictions.

To build the tasks from the source archives instead, extract the following files into the repository root.

- `2_alto_i_obrazy_1918-45.zip` contains `data/raw/alto/` and `data/raw/images/`. It includes 140 interwar pages and 95 occupation-era pages with matching scans and ALTO metadata.
- `1_dane_niepubliczne.zip` contains `data/raw/wbc/`, with OCR for 145 issues. The download script fetches the WBC PDFs and renders their front pages to `data/raw/wbc_pages/`.

Use the unmarked scans for manual annotation. The visualization archive contains the detector's predictions. Keep scans, OCR files, tasks, and annotation exports local.

## Set up Label Studio on Windows

From the repository root, use PowerShell with Python 3.12.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install label-studio 'sentry-sdk<3' pandas Pillow requests PyMuPDF PyYAML opencv-python scipy
```

Run these two commands only when building tasks from the source archives. If any WBC downloads fail, the generator still creates tasks for the available pages and reports the count for each period.

```powershell
& $python -m scripts.fetch_wbc_pages --for-detection 10
& $python -m scripts.make_labelstudio_tasks --per-period 10
```

Start Label Studio.

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_labelstudio.ps1
```

1. Open `http://127.0.0.1:8080`, create a local account, and create a project named **J4 headline detection**.
2. In **Settings → Labeling Interface → Code**, paste the contents of `data/labelstudio/label_config.xml` and save.
3. In **Settings → Cloud Storage → Add Source Storage**, choose **Local Files** and enter the absolute path to `data/labelstudio/images`. Save the settings and leave folder synchronization off. [Label Studio local storage documentation](https://labelstud.io/guide/storage_local)
4. Import `data/labelstudio/tasks_blank.json`. If the team is still labeling clickbait blind, use the split imports instead. Import `tasks_blank_1_1918-45.json` first and `tasks_blank_2_prl.json` after that round is complete.
5. Draw one **Headline** box around each article title, covering all title lines. Exclude the masthead, date, photo captions, article body, and advertisements. Transcription is optional. Submit every reviewed page, including any page with zero headlines. Skip pages you have yet to finish reviewing.

## Export and evaluate

Export the project as full **JSON** to `data/labelstudio/export.json`. Run these commands from the repository root.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m scripts.labelstudio_to_gt data/labelstudio/export.json --pages-out data/labelstudio/completed_pages.csv
& $python -m scripts.eval_detection data/labelstudio/detections_line.csv --pages data/labelstudio/completed_pages.csv
```

The results are written to `reports/eval_detection.csv`. For the **Ours** column, report precision and recall for each period, the matching criterion (IoU ≥ 0.5 by default), and the number of completed pages from the `pages` column. Mark periods with no completed pages as unmeasured.
