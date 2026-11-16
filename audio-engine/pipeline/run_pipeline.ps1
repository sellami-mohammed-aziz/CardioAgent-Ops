$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Workdir = if ($env:WORKDIR) { $env:WORKDIR } else { Join-Path $Root "workdir" }
$DataDir = if ($env:DATA_DIR) { $env:DATA_DIR } else { Join-Path $Root "data\raw\train" }
$ExcludeSources = if ($env:EXCLUDE_SOURCES) { $env:EXCLUDE_SOURCES } else { "letter_e" }
if (-not $env:MLFLOW_TRACKING_URI) { $env:MLFLOW_TRACKING_URI = "http://localhost:5000" }

$DataDir = (Resolve-Path $DataDir).Path
New-Item -ItemType Directory -Force -Path $Workdir | Out-Null
Set-Location $Workdir

Write-Host "[1/7] data mining"
python "$Root\pipeline\01_data_mining.py" --data-dir $DataDir --group-regex "^(\d+)_"
Write-Host "[2/7] baseline features"
python "$Root\pipeline\02_baseline_features.py"
Write-Host "[3/7] segmentation"
python "$Root\pipeline\03_segmentation.py" --exclude-sources $ExcludeSources --save-images
Write-Host "[4/7] classical benchmark"
python "$Root\pipeline\04_benchmark_classical.py" --exclude-sources $ExcludeSources
Write-Host "[5/7] deep learning benchmark"
python "$Root\pipeline\05_benchmark_dl.py" --models cnn resnet18 transformer
Write-Host "[6/7] model comparison"
python "$Root\pipeline\06_compare_models.py" --dl oof_dl_cnn.csv oof_dl_resnet18.csv oof_dl_transformer.csv --ensemble proba_cycles_xgb_vote_all proba_rec_agg_svm proba_dl_resnet18
Write-Host "[7/7] final training"
python "$Root\pipeline\07_train_final.py" --exclude-sources $ExcludeSources
