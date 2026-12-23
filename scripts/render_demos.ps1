# Renders all Gnista demo screenshots and turntable GIFs into docs/.
# Run from the repository root on a desktop session with a GPU:
#   .\scripts\render_demos.ps1

$ErrorActionPreference = 'Stop'
$bin = Join-Path $PSScriptRoot '..\target\release\gnista.exe'
if (-not (Test-Path $bin)) {
    cargo build --release
}

$docs = Join-Path $PSScriptRoot '..\docs'
New-Item -ItemType Directory -Force -Path $docs | Out-Null

$demos = @(
    @{ name = 'city';       yaw = 42; pitch = 28; dist = 0.85 },
    @{ name = 'bridge';     yaw = 35; pitch = 22; dist = 0.90 },
    @{ name = 'industrial'; yaw = 48; pitch = 26; dist = 0.85 },
    @{ name = 'canyon';     yaw = 38; pitch = 30; dist = 0.90 },
    @{ name = 'terrain';    yaw = 40; pitch = 24; dist = 0.90 },
    @{ name = 'two-scans';  yaw = 40; pitch = 24; dist = 0.90 }
)

foreach ($d in $demos) {
    $png = Join-Path $docs "$($d.name).png"
    Write-Host "Rendering $png ..."
    & $bin --demo $d.name --screenshot $png --size 1280x720 --yaw $d.yaw --pitch $d.pitch --distance $d.dist

    $gif = Join-Path $docs "$($d.name).gif"
    Write-Host "Rendering $gif ..."
    & $bin --demo $d.name --export-gif $gif --size 800x450 --yaw $d.yaw --pitch $d.pitch --distance $d.dist --fps 12
}

Write-Host "Done. Rendered screenshots and turntable GIFs into $docs"
