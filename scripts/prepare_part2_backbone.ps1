param([string]$CacheRoot = $env:FEWSHOT_RUNTIME_ROOT)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $CacheRoot) { $CacheRoot = Join-Path $root 'third_party\fewshot-runtime' }
$source = Join-Path $root 'third_party\dinov2'
$commit = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
if (-not (Test-Path -LiteralPath $source)) {
    git clone https://github.com/facebookresearch/dinov2.git $source
    if ($LASTEXITCODE -ne 0) { throw 'DINOv2 clone failed' }
    git -C $source checkout --detach $commit
    if ($LASTEXITCODE -ne 0) { throw 'DINOv2 checkout failed' }
}
$actual = git -C $source rev-parse HEAD
if ($actual -ne $commit) { throw "Unexpected DINOv2 commit: $actual" }
$weights = Join-Path $CacheRoot 'wheels\dinov2_vits14_pretrain.pth'
$expectedHash = 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
New-Item -ItemType Directory -Force (Split-Path -Parent $weights) | Out-Null
if (-not (Test-Path -LiteralPath $weights)) {
    $temporary = "$weights.partial"
    curl.exe --fail --location --retry 3 --output $temporary 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth'
    if ($LASTEXITCODE -ne 0) { throw 'Official DINOv2 weights download failed' }
    if ((Get-FileHash -LiteralPath $temporary -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedHash) {
        throw 'Downloaded DINOv2 weights failed SHA256 verification'
    }
    Move-Item -LiteralPath $temporary -Destination $weights
}
if ((Get-FileHash -LiteralPath $weights -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedHash) {
    throw 'DINOv2 weight hash differs from the verified experiment artifact'
}
Write-Output "Verified official DINOv2 commit and weights: $weights"
