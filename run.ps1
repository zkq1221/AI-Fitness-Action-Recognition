$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$workspace = Split-Path -Parent $projectRoot
if ($projectRoot -match '[^\x00-\x7F]') {
    $alias = Join-Path ([System.IO.Path]::GetPathRoot($projectRoot)) 'AI_Fitness_Workspace'
    $link = Get-Item -LiteralPath $alias -ErrorAction Stop
    if ($link.LinkType -ne 'Junction' -or $link.Target.TrimEnd('\') -ne $workspace.TrimEnd('\')) {
        throw 'Expected an ASCII junction pointing to this workspace.'
    }
    $workspace = $alias
    $projectRoot = Join-Path $workspace (Split-Path -Leaf $projectRoot)
}
$cache = Join-Path $workspace 'cache'
$env:TEMP = Join-Path $cache 'tmp'
$env:TMP = $env:TEMP
$env:MPLCONFIGDIR = Join-Path $cache 'matplotlib'
$env:TORCH_HOME = Join-Path $cache 'torch'
$env:HF_HOME = Join-Path $cache 'huggingface'
$env:PIP_CACHE_DIR = Join-Path $cache 'pip'
$env:PYTHONPYCACHEPREFIX = Join-Path $cache 'pycache'
$env:PYTHONUTF8 = '1'
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
Push-Location $projectRoot
try {
    $python = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        $python = Join-Path $workspace 'AI-Fitness-Action-Recognition\.venv\Scripts\python.exe'
    }
    & $python @args
    $result = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $result
