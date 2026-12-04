# Tout ce qui suit l'entraînement Colab, dans l'ordre. Lancer depuis la racine du projet :
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
# Prérequis : models\colab\ contient les fichiers téléchargés depuis Mon Drive/odir/outputs/.
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src"
Remove-Item Env:ODIR_COLAB_DIR -ErrorAction SilentlyContinue

function Step($name, [scriptblock]$cmd) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "échec : $name" }
}

Step "1. Export ONNX et vérification d'équivalence" { python -m odir.export_onnx }
Step "2. Évaluation sur le test (environ 10 min)"     { python -m odir.evaluate }
Step "3. Grad-CAM (environ 10 min)"                   { python -m odir.gradcam }
Step "4. Tests"                                        { python -m pytest -q }
Step "5. Temps de prédiction, en direct"               { python scripts\bench_latency.py }
Step "6. Image Docker"                                 { docker build -t odir-api:latest . }
docker rm -f odir-api 2>$null | Out-Null
Step "7. Lancement du conteneur"                       { docker run -d --name odir-api -p 8000:8000 odir-api:latest }
for ($i = 0; $i -lt 60; $i++) {
    try { Invoke-RestMethod http://localhost:8000/health -TimeoutSec 2 | Out-Null; break }
    catch { Start-Sleep -Seconds 1 }
}
Step "8. Temps de prédiction, à travers l'API Docker"  { python scripts\bench_latency.py --url http://localhost:8000 --label docker_api }
docker stop odir-api | Out-Null
Write-Host "`nTerminé : voir reports\RESULTS.md, reports\*.png, reports\latency.json" -ForegroundColor Green
