$ErrorActionPreference = "Stop"

$projectRoot = Split-Path $PSScriptRoot -Parent
$destination = Join-Path $projectRoot "archive\download"

if (-not (Get-Command kaggle -ErrorAction SilentlyContinue)) {
    throw "Kaggle CLI introuvable. Installez-le avec 'python -m pip install kaggle' puis configurez vos identifiants Kaggle hors du dépôt."
}

New-Item -ItemType Directory -Path $destination -Force | Out-Null
& kaggle datasets download -d "anassiguedmi/moroccan-zellige" -p $destination
if ($LASTEXITCODE -ne 0) {
    throw "Le téléchargement Kaggle a échoué (code $LASTEXITCODE). Vérifiez vos identifiants et l'accès au jeu."
}

Write-Output "Archive téléchargée dans $destination. Vérifiez la licence, puis extrayez les images dans archive\moroccan-zellige."
