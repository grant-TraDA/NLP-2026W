$out = "results/night1-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
New-Item -ItemType Directory -Path $out | Out-Null

foreach ($benchmark in @("arc-challenge", "gsm8k", "math500")) {
    python -u scripts/eval_poc.py --benchmark $benchmark --device cuda `
        --output-json "$out/$benchmark.json" 2>&1 |
        Tee-Object -FilePath "$out/$benchmark.log"

    if ($LASTEXITCODE -ne 0) {
        Write-Warning "$benchmark failed. See $out/$benchmark.log."
    }
}