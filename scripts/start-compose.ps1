param([switch] $Cpu, [switch] $PrepareOnly)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$compose = @('compose', '-f', 'compose.yaml')
$config = & docker @compose config --format json --no-env-resolution
if ($LASTEXITCODE -ne 0) { throw 'Unable to read Docker Compose configuration.' }
$provider = ($config | ConvertFrom-Json).services.app.environment.RAG_LLM_PROVIDER
$up = @('up', '--build', '--detach', '--wait')

function Start-Inference([string[]] $ComposeArgs) {
    & docker @ComposeArgs @up | Out-Host
    if ($LASTEXITCODE -ne 0) { return $false }
    & docker @ComposeArgs exec -T app python -m app.launcher probe | Out-Host
    return ($LASTEXITCODE -eq 0)
}

if ($PrepareOnly) {
    & docker @compose build app
    if ($LASTEXITCODE -ne 0) { throw 'Docker image build failed.' }
    if ($provider -eq 'local') {
        & docker @compose --profile local-llm run --rm prepare-qwen
        if ($LASTEXITCODE -ne 0) { throw 'Qwen preparation failed.' }
    }
    return
}

if ($provider -ne 'local') {
    & docker @compose --profile local-llm stop llm
    if ($LASTEXITCODE -ne 0) { throw 'Unable to stop the local model.' }
    & docker @compose @up
    if ($LASTEXITCODE -ne 0) { throw 'Docker Compose startup failed.' }
    return
}

$profile = @('--profile', 'local-llm')
if (!$Cpu -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    $devices = & nvidia-smi -L
    if ($LASTEXITCODE -eq 0 -and $devices -match '^GPU \d+:') {
        $gpu = $compose + @('-f', 'compose.cuda.yaml') + $profile
        if (Start-Inference $gpu) { return }
        $mtp = & docker @gpu config --format json --no-env-resolution
        if ($LASTEXITCODE -eq 0 -and
            ($mtp | ConvertFrom-Json).services.llm.environment.RAG_LLM_MTP -match '^(1|true|t|yes|y|on)$') {
            Write-Host 'Retrying CUDA without MTP.'
            $env:RAG_LLM_MTP = 'false'
            if (Start-Inference $gpu) { return }
        }
        Write-Host 'CUDA is unavailable. Selecting CPU.'
    }
}
if (!(Start-Inference ($compose + $profile))) { throw 'Local CPU inference failed.' }
