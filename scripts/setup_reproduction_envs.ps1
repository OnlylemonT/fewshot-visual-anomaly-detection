param(
    [string]$EnvRoot = $env:FEWSHOT_RUNTIME_ROOT,
    [ValidateSet('cpu', 'cuda')][string]$Device = 'cpu',
    [switch]$IncludeAnomalyCLIP
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
if (-not $EnvRoot) {
    $EnvRoot = Join-Path $repoRoot 'third_party\fewshot-runtime'
}
$EnvRoot = [System.IO.Path]::GetFullPath($EnvRoot)
$wheelIndex = if ($Device -eq 'cuda') { 'cu118' } else { 'cpu' }

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE" }
}

$previous = @{}
foreach ($name in @('CONDA_PKGS_DIRS', 'PIP_CACHE_DIR', 'TEMP', 'TMP', 'MPLCONFIGDIR')) {
    $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
Push-Location $repoRoot
try {
    New-Item -ItemType Directory -Force $EnvRoot | Out-Null
    $env:CONDA_PKGS_DIRS = Join-Path $EnvRoot 'conda_pkgs'
    $env:PIP_CACHE_DIR = Join-Path $EnvRoot 'pip_cache'
    $env:TEMP = Join-Path $EnvRoot 'tmp'
    $env:TMP = $env:TEMP
    $env:MPLCONFIGDIR = Join-Path $EnvRoot 'matplotlib'
    New-Item -ItemType Directory -Force $env:TEMP, $env:PIP_CACHE_DIR, $env:MPLCONFIGDIR | Out-Null
    $specs = @(@{Name='AnomalyDINO'; Python='3.11'; Torch='2.7.1'; Vision='0.22.1'; Commit='b9d1c2648e3a5247437d4d953d907a8f3d994457'})
    if ($IncludeAnomalyCLIP) {
        $specs += @{Name='AnomalyCLIP'; Python='3.10'; Torch='2.0.0'; Vision='0.15.1'; Commit='3911738c0867544f545a076ad78f3f11d9ecbfdf'}
    }
    foreach ($spec in $specs) {
        $key = $spec.Name.ToLowerInvariant()
        $source = Join-Path $repoRoot "third_party\$($spec.Name)"
        if (-not (Test-Path -LiteralPath $source)) {
            $owner = if ($key -eq 'anomalydino') { 'dammsi' } else { 'zqhang' }
            Invoke-Checked git @('clone', "https://github.com/$owner/$($spec.Name).git", $source)
            Invoke-Checked git @('-C', $source, 'checkout', '--detach', $spec.Commit)
        }
        $actual = & git -C $source rev-parse HEAD
        if ($LASTEXITCODE -ne 0 -or $actual -ne $spec.Commit) {
            throw "Unexpected $($spec.Name) commit; inspect the existing clone before continuing."
        }
        $prefix = Join-Path $EnvRoot "$key-$Device"
        $python = Join-Path $prefix 'python.exe'
        if (-not (Test-Path -LiteralPath $python)) {
            Invoke-Checked conda @('create', '--prefix', $prefix, "python=$($spec.Python)", 'pip', '-y', '--override-channels', '-c', 'defaults')
        }
        Invoke-Checked $python @('-m', 'pip', 'install', "torch==$($spec.Torch)", "torchvision==$($spec.Vision)", '--index-url', "https://download.pytorch.org/whl/$wheelIndex", '--no-warn-script-location', '-c', "config/requirements-$key.txt")
        Invoke-Checked $python @('-m', 'pip', 'install', '-r', "config/requirements-$key.txt", '--no-warn-script-location')
        Invoke-Checked conda @('env', 'config', 'vars', 'set', '-p', $prefix,
            "FEWSHOT_RUNTIME_ROOT=$EnvRoot",
            "MPLCONFIGDIR=$env:MPLCONFIGDIR",
            "TORCH_HOME=$(Join-Path $EnvRoot 'torch_cache')",
            "HF_HOME=$(Join-Path $EnvRoot 'hf_cache')",
            "XDG_CACHE_HOME=$(Join-Path $EnvRoot 'cache')")
        Invoke-Checked $python @('scripts/check_reproduction_env.py', $key, '--device', $Device)
        Write-Output "Ready: conda activate `"$prefix`""
    }
}
finally {
    Pop-Location
    foreach ($name in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
    }
}
