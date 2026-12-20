$ErrorActionPreference = "Stop"

$projectRoot = Split-Path $PSScriptRoot -Parent
$sourceRoot = Join-Path $projectRoot "archive\moroccan-zellige"
$sourceUrl = "https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige"
$licenseUrl = "https://opendatacommons.org/licenses/dbcl/1-0/"
$outputPath = Join-Path $PSScriptRoot "sources.csv"

if (-not (Test-Path $sourceRoot)) {
    throw "Dossier source introuvable : $sourceRoot"
}

$rows = Get-ChildItem $sourceRoot -Recurse -File |
    Where-Object { $_.Extension -match '^\.(jpg|jpeg|png|bmp|webp)$' } |
    ForEach-Object {
        [PSCustomObject]@{
            file = $_.FullName.Substring($projectRoot.Length + 1).Replace("\", "/")
            collection_creator = "Anass Iguedmi (dataset creator; individual image authors not identified)"
            collection_url = $sourceUrl
            database_license = "ODbL 1.0"
            contents_license = "DbCL 1.0, as declared by Kaggle"
            license_url = $licenseUrl
            verification_status = "collection metadata verified; individual image attribution pending"
            notes = "Kaggle page provides collection-level metadata only; local RAR version not verified by hash"
        }
    }

$rows | Export-Csv -Path $outputPath -NoTypeInformation -Encoding UTF8
Write-Output "Manifest generated: $($rows.Count) images - $outputPath"
