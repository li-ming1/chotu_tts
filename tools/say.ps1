# Forward the checkout shortcut to the same script shipped with the Agent Skill.
[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Text,
    [int]$Port,
    [string]$Token,
    [string]$Voice,
    [double]$Rate,
    [switch]$Stop,
    [switch]$Setup
)

& (Join-Path $PSScriptRoot '..\skill\chotu-tts\scripts\say.ps1') @PSBoundParameters
