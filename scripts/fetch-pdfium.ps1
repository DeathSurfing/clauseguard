# Download the prebuilt Pdfium library used for PDF support.
#
# The artifact comes from https://github.com/bblanchon/pdfium-binaries and is
# extracted to vendor/pdfium/win-x64/, so pdfium.dll lands at
# vendor/pdfium/win-x64/bin/pdfium.dll. That directory is git-ignored.

$ErrorActionPreference = "Stop"

$repository = Split-Path -Parent $PSScriptRoot
$destination = Join-Path $repository "vendor/pdfium/win-x64"
$url = "https://github.com/bblanchon/pdfium-binaries/releases/latest/download/pdfium-win-x64.tgz"
$archive = Join-Path ([System.IO.Path]::GetTempPath()) "pdfium-win-x64.tgz"

Write-Host "Downloading $url"
Invoke-WebRequest -Uri $url -OutFile $archive

New-Item -ItemType Directory -Force -Path $destination | Out-Null
Write-Host "Extracting to $destination"
tar -xzf $archive -C $destination

$library = Join-Path $destination "bin/pdfium.dll"
if (-not (Test-Path $library)) {
    throw "pdfium.dll was not found at $library"
}

Write-Host "Pdfium is ready. Set PDFIUM_LIBRARY_PATH to:"
Write-Host "  $library"
