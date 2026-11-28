param([switch] $Cpu, [switch] $NoBrowser, [switch] $PrepareOnly, [switch] $Docker)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
if ($Docker) {
    & (Join-Path $PSScriptRoot 'start-compose.ps1') -Cpu:$Cpu -PrepareOnly:$PrepareOnly
    return
}

if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { throw 'The portable launcher requires x64 Windows.' }
$ragTools = Join-Path (Get-Location).Path '.tools'
New-Item -Path $ragTools -ItemType Directory -Force | Out-Null
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

function Get-Sha256([string] $Path) {
    $stream = [IO.File]::OpenRead((Resolve-Path -LiteralPath $Path).Path)
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '') }
    finally { $sha.Dispose(); $stream.Dispose() }
}

function Install-Archive($Url, $Hash, $Name) {
    $zip = Join-Path $ragTools "$Name.zip"
    $target = Join-Path $ragTools $Name
    if (!(Test-Path -LiteralPath $zip) -or (Get-Sha256 $zip) -ne $Hash) {
        $partial = "$zip.download"
        try {
            Write-Host "Downloading $Name..."
            Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $partial
            if ((Get-Sha256 $partial) -ne $Hash) { throw "Checksum mismatch: $Name" }
            Move-Item -LiteralPath $partial -Destination $zip -Force
        } finally {
            if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial }
        }
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [IO.Compression.ZipFile]::OpenRead($zip)
    try {
        foreach ($entry in $archive.Entries) {
            if (!$entry.Name) { continue }
            $destination = [IO.Path]::GetFullPath((Join-Path $target $entry.FullName))
            if (!$destination.StartsWith("$target\", [StringComparison]::OrdinalIgnoreCase)) {
                throw "Invalid archive path: $($entry.FullName)"
            }
            [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($destination)) | Out-Null
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $destination, $true)
        }
    } finally { $archive.Dispose() }
    return $target
}

function Run-Checked([string] $Program, [string[]] $Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with code $LASTEXITCODE" }
}

$uvCommand = Get-Command uv.exe -ErrorAction SilentlyContinue
$portableUv = if ($uvCommand) { $uvCommand.Source } else {
    $uvBase = Join-Path $ragTools 'uv-0.11.8'
    $uvFile = if (Test-Path -LiteralPath $uvBase) {
        Get-ChildItem -LiteralPath $uvBase -Filter uv.exe -File -Recurse | Select-Object -First 1
    }
    if (!$uvFile) {
        $uvUrl = 'https://files.pythonhosted.org/packages/f9/9b/a91a9c60dcae0e1e3da06377d38f32118a523697d461fe41bc9f117ecf59/uv-0.11.8-py3-none-win_amd64.whl'
        $null = Install-Archive $uvUrl '306c624c68d95dd7ea3647675323d72c1abc25f91c3e92ae4cd6f0f11b508726' 'uv-0.11.8'
        $uvFile = Get-ChildItem -LiteralPath $uvBase -Filter uv.exe -File -Recurse | Select-Object -First 1
    }
    $uvFile.FullName
}

$env:UV_CACHE_DIR = Join-Path (Get-Location).Path '.uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Get-Location).Path '.uv-python'
$env:UV_PROJECT_ENVIRONMENT = Join-Path $ragTools 'venv'
Run-Checked $portableUv @('sync', '--locked', '--python', '3.12', '--no-dev', '--no-install-project')
$python = Join-Path $env:UV_PROJECT_ENVIRONMENT 'Scripts\python.exe'
$launchArgs = @('-m', 'app.launcher', 'windows')
if ($Cpu) { $launchArgs += '--cpu' }
if ($NoBrowser) { $launchArgs += '--no-browser' }
if ($PrepareOnly) { $launchArgs += '--prepare-only' }
Run-Checked $python $launchArgs
