<#
.SYNOPSIS
  Dodaje issueje prema zahtjevima okvirne teme 8 (scripts\issues_tema8.json) u postojeći repozitorij.
.PRIMJER
  powershell -ExecutionPolicy Bypass -File scripts\novi_issues.ps1
#>
param(
    [string]$Repo = "dstg-stabla-ml",
    [string]$Rafael = "rbistrici22",
    [string]$Antonio = "aborjan1"
)
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

& gh auth status *> $null
if ($LASTEXITCODE -ne 0) { throw "Nisi prijavljen u gh. Pokreni: gh auth login --web" }
if (-not (Test-Path "scripts\issues_tema8.json")) { throw "Pokreni iz korijena projekta." }

$me = ((& gh api user --jq .login) | Select-Object -Last 1).ToString().Trim()
$full = "$me/$Repo"
$korisnici = @{ "David" = @($me); "Rafael" = @($Rafael); "Antonio" = @($Antonio) }
$korisnici["svi"] = @($me, $Rafael, $Antonio)

$data = Get-Content "scripts\issues_tema8.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$postojeci = (& gh issue list -R $full --state all --limit 300 --json title | Out-String | ConvertFrom-Json).title

$tmp = [System.IO.Path]::GetTempFileName()
$utf8 = New-Object System.Text.UTF8Encoding $false
foreach ($i in $data.issues) {
    if ($postojeci -contains $i.title) { Write-Host "   = već postoji: $($i.title)"; continue }
    [System.IO.File]::WriteAllText($tmp, $i.body, $utf8)
    $a = @("issue", "create", "-R", $full, "--title", $i.title, "--body-file", $tmp, "--milestone", $i.milestone)
    foreach ($l in $i.labels) { $a += @("--label", $l) }
    $url = ((& gh @a 2>&1) | Select-Object -Last 1).ToString().Trim()
    if ($LASTEXITCODE -ne 0) { Write-Host "   ! nije uspjelo: $($i.title)`n     $url" -ForegroundColor Red; continue }
    $n = ($url -split "/")[-1]
    foreach ($u in $korisnici[$i.assignee]) {
        & gh issue edit $n -R $full --add-assignee $u *> $null
        if ($LASTEXITCODE -ne 0) { Write-Host "   ! #${n}: ne mogu dodijeliti $u" -ForegroundColor Yellow }
    }
    Write-Host ("   #{0,-3} {1}" -f $n, $i.title)
}
Remove-Item $tmp -ErrorAction SilentlyContinue
Write-Host "Gotovo: https://github.com/$full/issues" -ForegroundColor Green
