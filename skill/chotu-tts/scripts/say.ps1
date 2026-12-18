# Speak one reply through the local Windows daemon.
[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Text,
    [ValidateRange(1, 65535)][int]$Port = 7788,
    [string]$Token,
    [string]$Voice,
    [ValidateRange(0.5, 2.0)][double]$Rate,
    [switch]$Stop,
    [switch]$Setup
)

$ErrorActionPreference = 'Stop'
# The skill ZIP contains assets. In a checkout build.bat places the EXE at the root.
$exe = $env:CHOTU_TTS
if (-not $exe) {
    $exe = Join-Path $PSScriptRoot '..\assets\chotu_tts.exe'
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
        $exe = Join-Path $PSScriptRoot '..\..\..\chotu_tts.exe'
    }
}
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
    throw 'Missing chotu_tts.exe. Extract the complete skill ZIP, run build.bat in the source tree, or set CHOTU_TTS to the executable path.'
}
$exe = (Resolve-Path -LiteralPath $exe).Path
$root = Split-Path -Parent $exe
if ($Setup) {
    & (Join-Path $root 'tools\setup-english.ps1')
    return
}

$body = ($Text -join ' ').Trim()
if (-not ($body -or $Stop -or $Voice -or $Rate)) {
    throw 'Use say.ps1 "Hello." or specify -Setup, -Voice, -Rate or -Stop.'
}
if ($body -cmatch '[\u0800-\u200F\u2020-\u2025\u2027-\uFFFF]') {
    throw 'English only. Use English text with ordinary punctuation.'
}
if ($body -match '(?:^|[.!?]\s+|[\r\n])\s*@') { throw 'A leading @ is reserved for daemon commands.' }
if ($Voice -and ($Voice -notmatch '^[\w-]+$' -or -not (Test-Path -LiteralPath (Join-Path $root "$Voice.bin") -PathType Leaf))) {
    throw "Unknown voice '$Voice'. Check the .bin files beside chotu_tts.exe."
}

function Connect-Once {
    $c = New-Object Net.Sockets.TcpClient
    try {
        $c.Connect([Net.IPAddress]::Parse('127.0.0.1'), $Port)
        return $c
    } catch {
        $c.Close()
        return $null
    }
}

function Start-Daemon {
    foreach ($name in 'model.weights', 'vocab.json', 'af_heart.bin') {
        if (-not (Test-Path -LiteralPath (Join-Path $root $name) -PathType Leaf)) {
            throw "Missing $name beside chotu_tts.exe. Extract the complete package."
        }
    }
    foreach ($name in 'espeak-ng.dll', 'espeak-ng-data\en_dict', 'espeak-ng-data\phontab') {
        if (-not (Test-Path -LiteralPath (Join-Path $root $name) -PathType Leaf)) {
            throw "Missing $name. Run say.ps1 -Setup once for English speech."
        }
    }
    $arguments = @('--serve', $Port, '-p', '-q')
    if ($Token) { $arguments += @('--token', ('"' + $Token + '"')) }
    $daemon = Start-Process -FilePath $exe -ArgumentList $arguments -WindowStyle Hidden -PassThru
    for ($i = 0; $i -lt 120; $i++) {
        Start-Sleep -Milliseconds 100
        $client = Connect-Once
        if ($client) { return $client }
        if ($daemon.HasExited) { break }
    }
    throw "chotu_tts failed to start on 127.0.0.1:$Port"
}

function Send-Lines([string[]]$lines) {
    $client = Connect-Once
    if (-not $client) {
        if ($Stop -and -not ($body -or $Voice -or $Rate)) { return }
        $client = Start-Daemon
    }
    try {
        $bytes = [Text.Encoding]::UTF8.GetBytes(($lines -join "`n") + "`n")
        $client.GetStream().Write($bytes, 0, $bytes.Length)
    } finally {
        $client.Close()
    }
}

# During playback the daemon reads just one command per control connection.
if ($Stop) { Send-Lines '@stop' }
if ($Rate) { Send-Lines "@rate $Rate" }
if ($Voice) { Send-Lines "@voice $Voice" }

if ($body) {
    $lines = [regex]::Split($body, '(?<=[.!?])\s+')
    if ($Token) { $lines = @($Token) + $lines }
    Send-Lines $lines
}
