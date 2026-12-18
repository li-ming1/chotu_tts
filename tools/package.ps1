# Build both Windows distributions from an explicit file list in fresh folders.
[CmdletBinding()]
param([string]$Destination = 'release')

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
if (-not $out.StartsWith($root + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose a release directory inside the project.'
}
$cliName = 'chotu-tts-win-x64'
$skillName = 'chotu-tts-skill-win-x64'
$outputs = @("$cliName.zip", "$skillName.zip", 'SHA256SUMS.txt')
if (Test-Path -LiteralPath $out) {
    foreach ($item in Get-ChildItem -Force -LiteralPath $out) {
        if ($item.PSIsContainer -or $item.Name -notin $outputs) {
            throw "Found $($item.Name) in $out. Choose a clean directory with -Destination."
        }
    }
}

function Get-Digest([string]$Path) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        $hash = $sha.ComputeHash([IO.File]::ReadAllBytes($Path))
        return [BitConverter]::ToString($hash).Replace('-', '').ToLowerInvariant()
    } finally {
        $sha.Dispose()
    }
}

function Write-Checksums([string]$Folder) {
    $manifest = Join-Path $Folder 'SHA256SUMS.txt'
    $lines = foreach ($path in [IO.Directory]::GetFiles($Folder, '*', 'AllDirectories') | Sort-Object) {
        $relative = $path.Substring($Folder.Length + 1).Replace('\', '/')
        '{0}  {1}' -f (Get-Digest $path), $relative
    }
    [IO.File]::WriteAllLines($manifest, [string[]]$lines, [Text.Encoding]::ASCII)
}

$runtime = @('chotu_tts.exe', 'model.weights', 'vocab.json', 'tools/setup-english.ps1',
             'af_bella.bin', 'af_heart.bin', 'af_nicole.bin', 'am_adam.bin',
             'am_fenrir.bin', 'am_michael.bin', 'bf_emma.bin', 'bm_lewis.bin')
$legal = @('LICENSE', 'NOTICE', 'licenses/Apache-2.0.txt', 'licenses/ONNXRuntime-MIT.txt')
function Copy-Payload([string[]]$Files, [string]$Folder) {
    foreach ($file in $Files) {
        $target = Join-Path $Folder $file
        [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target)) | Out-Null
        [IO.File]::Copy((Join-Path $root $file), $target)
    }
}

if ((Get-Digest (Join-Path $root 'model.weights')) -ne '1a87a977d58b01aebf01f836da116d22411b481cad5a807467cdc5c5708d4eb2') {
    throw 'model.weights does not match the Chotu-TTS revision in NOTICE.'
}
$work = Join-Path $root ('.release-' + [guid]::NewGuid().ToString('N'))
$artifacts = Join-Path $work 'archives'
[IO.Directory]::CreateDirectory($artifacts) | Out-Null
try {
    $cli = Join-Path $work $cliName
    $skill = Join-Path $work 'chotu-tts'
    Copy-Payload ($legal + $runtime) $cli
    Copy-Item -LiteralPath (Join-Path $root 'docs/QUICKSTART.md') -Destination (Join-Path $cli 'README.md')
    Copy-Payload $legal $skill
    Copy-Payload $runtime (Join-Path $skill 'assets')
    $scripts = Join-Path $skill 'scripts'
    [IO.Directory]::CreateDirectory($scripts) | Out-Null
    Copy-Item -LiteralPath (Join-Path $root 'skill/chotu-tts/SKILL.md') -Destination $skill
    Copy-Item -LiteralPath (Join-Path $root 'skill/chotu-tts/scripts/say.ps1') -Destination $scripts
    Write-Checksums $cli
    Write-Checksums $skill
    [IO.Compression.ZipFile]::CreateFromDirectory($cli, (Join-Path $artifacts $outputs[0]), 'Optimal', $true)
    [IO.Compression.ZipFile]::CreateFromDirectory($skill, (Join-Path $artifacts $outputs[1]), 'Optimal', $true)
    Write-Checksums $artifacts

    # Complete both archives before replacing existing ones. Publish checksums last.
    [IO.Directory]::CreateDirectory($out) | Out-Null
    foreach ($name in $outputs) {
        Copy-Item -LiteralPath (Join-Path $artifacts $name) -Destination $out -Force
    }
    Write-Host "Windows x64 packages ready in $out"
} finally {
    if ([IO.Path]::GetDirectoryName($work) -eq $root) {
        Remove-Item -LiteralPath $work -Recurse -Force
    }
}
