$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$root = Join-Path $repo 'data/labelstudio'
$executable = Join-Path $repo '.venv/Scripts/label-studio.exe'

if (-not (Test-Path -LiteralPath $executable)) {
    throw 'Install Label Studio in .venv as described in annotation/label-studio-j4.md.'
}
if (-not (Test-Path -LiteralPath (Join-Path $root 'tasks_blank.json'))) {
    throw 'Generate tasks first with python -m scripts.make_labelstudio_tasks.'
}

$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = 'true'
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = $root
& $executable start --internal-host 127.0.0.1 --port 8080 --data-dir (Join-Path $root 'studio') --no-browser
exit $LASTEXITCODE
