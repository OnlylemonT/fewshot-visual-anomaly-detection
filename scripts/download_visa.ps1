param(
    [int]$Segments = 16,
    [string]$OutDir = "data"
)

$ErrorActionPreference = "Stop"

$proj = Split-Path -Parent $PSScriptRoot
$outFile = Join-Path $proj "$OutDir\VisA_20220922.tar"
$url = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"

New-Item -ItemType Directory -Force -Path (Join-Path $proj $OutDir) | Out-Null

Write-Host "Fetching file size..."
$headers = & curl.exe -sI --ssl-no-revoke $url
$size = 0
foreach ($line in $headers) {
    if ($line -match '(?i)^content-length:\s*(\d+)') {
        $size = [long]$Matches[1]
    }
}
if ($size -le 0) { throw "Could not determine file size." }
Write-Host ("File size: {0:N0} bytes ({1:N1} MB), {2} segments" -f $size, ($size / 1MB), $Segments)

$segSize = [math]::Ceiling($size / $Segments)
$jobs = @()
for ($i = 0; $i -lt $Segments; $i++) {
    $start = $i * $segSize
    if ($start -ge $size) { break }
    $end = [math]::Min($start + $segSize - 1, $size - 1)
    $part = Join-Path $proj "$OutDir\part_$('{0:D2}' -f $i)"
    $jobs += Start-Job -ScriptBlock {
        param($u, $s, $e, $o)
        & curl.exe -s -L --ssl-no-revoke --retry 5 --range "$s-$e" -o $o $u
        if ($LASTEXITCODE -ne 0) { Write-Error "Segment $s failed" }
    } -ArgumentList $url, $start, $end, $part
}

Write-Host "Downloading $($jobs.Count) segments in parallel..."
$jobs | Wait-Job | Out-Null
foreach ($j in $jobs) {
    if ($j.State -ne "Completed") {
        Receive-Job $j -ErrorAction SilentlyContinue
        $jobs | Remove-Job -Force
        throw "One or more download segments failed."
    }
}

Write-Host "Joining segments..."
$stream = [System.IO.File]::OpenWrite($outFile)
try {
    for ($i = 0; $i -lt $jobs.Count; $i++) {
        $part = Join-Path $proj "$OutDir\part_$('{0:D2}' -f $i)"
        $bytes = [System.IO.File]::ReadAllBytes($part)
        $stream.Write($bytes, 0, $bytes.Length)
        Remove-Item -LiteralPath $part -Force
    }
} finally {
    $stream.Dispose()
}
$jobs | Remove-Job -Force

$actual = (Get-Item -LiteralPath $outFile).Length
if ($actual -ne $size) { throw "Size mismatch: expected $size, got $actual" }
Write-Host ("Done: {0:N1} MB written to {1}" -f ($actual / 1MB), $outFile)

