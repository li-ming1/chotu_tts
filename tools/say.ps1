# Send text to the resident chotu_tts daemon and return at once -- the audio keeps
# playing after this script exits. Starts the daemon (once, ~3 s) if it is down.
#
#   .\say.ps1 "Hello there."
#   .\say.ps1 -Voice am_adam -Rate 1.2 "Faster and lower."
#   .\say.ps1 -Stop                       # cut off whatever is speaking, right now
[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Text,
    [int]$Port = 7788,
    [string]$Token = "",
    [string]$Voice = "",
    [double]$Rate = 0,
    [switch]$Stop
)

$exe = if ($env:CHOTU_TTS) { $env:CHOTU_TTS } else { Join-Path $PSScriptRoot '..\chotu_tts.exe' }
$exe = [IO.Path]::GetFullPath($exe)
if (-not (Test-Path $exe)) { Write-Error "chotu_tts.exe not found: $exe (set `$env:CHOTU_TTS)"; exit 1 }

function Connect-Once {
    try {
        $c = New-Object Net.Sockets.TcpClient
        $c.Connect([Net.IPAddress]::Parse('127.0.0.1'), $Port)   # IPAddress overload refuses instantly
        return $c
    } catch { return $null }
}

function Ensure-Daemon {
    $c = Connect-Once
    if ($c) { $c.Close(); return }
    $a = @('--serve', $Port, '-p')
    if ($Token) { $a += @('--token', $Token) }
    Start-Process -FilePath $exe -ArgumentList $a -WindowStyle Hidden
    for ($i = 0; $i -lt 120; $i++) {          # listen() opens before the model loads
        Start-Sleep -Milliseconds 100
        $c = Connect-Once
        if ($c) { $c.Close(); return }
    }
    throw "chotu_tts daemon did not come up on 127.0.0.1:$Port"
}

function Send-Lines([string[]]$lines) {
    $c = Connect-Once
    if (-not $c) { throw "lost the daemon on 127.0.0.1:$Port" }
    $bytes = [Text.Encoding]::UTF8.GetBytes(($lines -join "`n") + "`n")
    $s = $c.GetStream()
    $s.Write($bytes, 0, $bytes.Length)
    $s.Flush()
    $c.Close()
}

Ensure-Daemon

# control goes on its own connection: the daemon runs it immediately, even mid-sentence
$ctrl = New-Object 'System.Collections.Generic.List[string]'
if ($Stop) { $ctrl.Add('@stop') }
if ($Rate -gt 0) { $ctrl.Add("@rate $Rate") }
if ($Voice) { $ctrl.Add("@voice $Voice") }
if ($ctrl.Count) { Send-Lines $ctrl }

# one line per sentence: the model resets per line, so punctuation is respected
$body = ($Text -join ' ').Trim()
if ($body) {
    $lines = New-Object 'System.Collections.Generic.List[string]'
    if ($Token) { $lines.Add($Token) }
    foreach ($s in [regex]::Split($body, '(?<=[.!?])\s+')) {
        $t = $s.Trim()
        if ($t) { $lines.Add($t) }
    }
    Send-Lines $lines
}
