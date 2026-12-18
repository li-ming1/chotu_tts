# Install the English eSpeak NG files. Read the wheel as a ZIP without running its code.
[CmdletBinding()]
param([string]$Wheel)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$url = 'https://files.pythonhosted.org/packages/9d/ed/a3d872fbad4f3a3f3db0e8c31768ab14e77cd77306de16b8b20b1e1df7ea/espeakng_loader-0.2.4-py3-none-win_amd64.whl'
$expected = '41f1e08ac9deda2efd1ea9de0b81dab9f5ae3c4b24284f76533d0a7b1dd7abd7'
$files = @(
    'espeak-ng-data/en_dict', 'espeak-ng-data/intonations', 'espeak-ng-data/phondata',
    'espeak-ng-data/phonindex', 'espeak-ng-data/phontab', 'espeak-ng-data/lang/gmw/en',
    'espeak-ng-data/lang/gmw/en-029', 'espeak-ng-data/lang/gmw/en-GB-x-rp',
    'espeak-ng-data/lang/gmw/en-US', 'espeak-ng.dll'
)

Add-Type -AssemblyName System.IO.Compression.FileSystem
$staging = Join-Path $root ('.english-' + [guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($staging) | Out-Null
$sha = [Security.Cryptography.SHA256]::Create()
try {
    if ($Wheel) {
        $Wheel = (Resolve-Path -LiteralPath $Wheel).Path
    } else {
        $Wheel = Join-Path $staging 'download.whl'
        Write-Host 'Downloading eSpeak NG (GPL-3.0-or-later) from PyPI for local English speech.'
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $Wheel -TimeoutSec 90
    }
    $digest = [BitConverter]::ToString($sha.ComputeHash([IO.File]::ReadAllBytes($Wheel))).Replace('-', '')
    if ($digest -ne $expected) { throw 'SHA256 mismatch. Use the espeakng-loader 0.2.4 Windows x64 wheel.' }

    # Check all files before adding missing ones. Publish the DLL last so an interrupted
    # first install can be resumed by running the same command again.
    $zip = [IO.Compression.ZipFile]::OpenRead($Wheel)
    try {
        foreach ($name in $files) {
            $entry = $zip.GetEntry("espeakng_loader/$name")
            $temp = Join-Path $staging $name
            $target = Join-Path $root $name
            [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($temp)) | Out-Null
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $temp)
            if ([IO.File]::Exists($target)) {
                $wanted = $sha.ComputeHash([IO.File]::ReadAllBytes($temp))
                $current = $sha.ComputeHash([IO.File]::ReadAllBytes($target))
                if ([BitConverter]::ToString($wanted) -ne [BitConverter]::ToString($current)) {
                    throw "Different file already installed at $target. Use a fresh runtime folder."
                }
            }
        }
    } finally {
        $zip.Dispose()
    }
    foreach ($name in $files) {
        $target = Join-Path $root $name
        if ([IO.File]::Exists($target)) { continue }
        [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target)) | Out-Null
        [IO.File]::Move((Join-Path $staging $name), $target)
    }
    Write-Host "English speech ready in $root"
} finally {
    $sha.Dispose()
    if ([IO.Path]::GetDirectoryName($staging) -eq $root) {
        Remove-Item -LiteralPath $staging -Recurse -Force
    }
}
