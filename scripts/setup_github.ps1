<#
.SYNOPSIS
  Stvara GitHub repozitorij za DSTG projekt, labele, milestoneove i 25 issueja iz scripts\issues.json.

.PREDUVJETI
  1) Git:        https://git-scm.com/download/win
  2) GitHub CLI: winget install --id GitHub.cli     (zatim zatvori i ponovno otvori PowerShell)
  3) Prijava:    gh auth login                       (GitHub.com -> HTTPS -> Login with a web browser)

.PRIMJER
  # pokreni iz korijena projekta (mape dstg-stabla-ml)
  powershell -ExecutionPolicy Bypass -File scripts\setup_github.ps1 -Rafael rafael-gh -Antonio antonio-gh

  # kad Rafael i Antonio prihvate pozivnicu, dodijeli im issueje:
  powershell -ExecutionPolicy Bypass -File scripts\setup_github.ps1 -Rafael rafael-gh -Antonio antonio-gh -SamoDodijeli
#>
param(
    [string]$Repo = "dstg-stabla-ml",
    [string]$Rafael = "",
    [string]$Antonio = "",
    [switch]$SamoDodijeli
)

# "Continue": Windows PowerShell 5.1 inače prekida rad čim gh/git ispišu bilo što na stderr.
# Greške provjeravamo ručno preko $LASTEXITCODE.
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

function Run-Gh {
    param([string[]]$GhArgs, [switch]$Tolerate)
    $out = & gh @GhArgs 2>&1
    if ($LASTEXITCODE -ne 0 -and -not $Tolerate) {
        throw "gh $($GhArgs -join ' ') nije uspio:`n$out"
    }
    return $out
}

# --- provjere ---
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) { throw "GitHub CLI (gh) nije instaliran. Pokreni: winget install --id GitHub.cli" }
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw "Git nije instaliran: https://git-scm.com/download/win" }
& gh auth status *> $null
if ($LASTEXITCODE -ne 0) { throw "Nisi prijavljen u gh. Pokreni: gh auth login" }
if (-not (Test-Path "scripts\issues.json")) { throw "Pokreni skriptu iz korijena projekta (mape u kojoj je README.md)." }

$me = ((Run-Gh @("api", "user", "--jq", ".login")) | Select-Object -Last 1).ToString().Trim()
$full = "$me/$Repo"
$data = Get-Content "scripts\issues.json" -Raw -Encoding UTF8 | ConvertFrom-Json

$korisnici = @{ "David" = @($me); "Rafael" = @(); "Antonio" = @() }
if ($Rafael)  { $korisnici["Rafael"]  = @($Rafael) }
if ($Antonio) { $korisnici["Antonio"] = @($Antonio) }
$korisnici["svi"] = @($korisnici["David"] + $korisnici["Rafael"] + $korisnici["Antonio"])

function Dodijeli {
    param($Issue, [int]$Broj)
    foreach ($u in $korisnici[$Issue.assignee]) {
        $r = Run-Gh @("issue", "edit", "$Broj", "-R", $full, "--add-assignee", $u) -Tolerate
        if ($LASTEXITCODE -ne 0) { Write-Host "   ! #${Broj}: ne mogu dodijeliti $u (pozivnica još nije prihvaćena?)" -ForegroundColor Yellow }
    }
}

if ($SamoDodijeli) {
    Write-Host "Dodjeljujem issueje u $full ..." -ForegroundColor Cyan
    # issueje tražimo po naslovu, pa redoslijed brojeva nije bitan
    $postojeci = Run-Gh @("issue", "list", "-R", $full, "--state", "all", "--limit", "200", "--json", "number,title") | Out-String | ConvertFrom-Json
    foreach ($i in $data.issues) {
        $p = $postojeci | Where-Object { $_.title -eq $i.title } | Select-Object -First 1
        if ($p) { Dodijeli $i $p.number } else { Write-Host "   ! nije pronađen: $($i.title)" -ForegroundColor Yellow }
    }
    Write-Host "Gotovo." -ForegroundColor Green
    exit 0
}

Write-Host "GitHub korisnik: $me  ->  repozitorij: $full" -ForegroundColor Cyan

# --- 1. lokalni git i početni commit ---
if (-not (git config user.name))  { throw "Postavi git ime: git config --global user.name ""Ime Prezime""" }
if (-not (git config user.email)) { throw "Postavi git e-mail: git config --global user.email ""tvoj@mail.com""" }
if (-not (Test-Path ".git")) {
    git init -b main | Out-Null
    git add .
    git commit -m "Početni kostur projekta: struktura, skripta za podatke, testovi, plan rada" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "git commit nije uspio." }
    Write-Host "1/5 Lokalni repozitorij i početni commit napravljeni."
} else {
    Write-Host "1/5 .git već postoji, preskačem git init."
}

# --- 2. repozitorij na GitHubu ---
& gh repo view $full *> $null
if ($LASTEXITCODE -eq 0) {
    Write-Host "2/5 Repozitorij $full već postoji, preskačem stvaranje." -ForegroundColor Yellow
} else {
    Run-Gh @("repo", "create", $full, "--private", "--source", ".", "--remote", "origin", "--push",
             "--description", "DSTG projekt: Stabla u strojnom učenju (FOI 2026./2027.)") | Out-Null
    Write-Host "2/5 Privatni repozitorij stvoren i kod poslan: https://github.com/$full"
}

# --- 3. suradnici ---
foreach ($u in @($Rafael, $Antonio)) {
    if ($u) {
        Run-Gh @("api", "-X", "PUT", "repos/$full/collaborators/$u", "-f", "permission=push") -Tolerate | Out-Null
        Write-Host "3/5 Pozivnica poslana: $u"
    }
}
if (-not $Rafael -or -not $Antonio) { Write-Host "3/5 Nisu zadana sva korisnička imena (-Rafael, -Antonio): pozovi ih ručno u Settings -> Collaborators." -ForegroundColor Yellow }

# --- 4. labele i milestoneovi ---
foreach ($l in $data.labels) {
    Run-Gh @("label", "create", $l.name, "--color", $l.color, "--description", $l.description, "--force", "-R", $full) | Out-Null
}
$postojeci = @(Run-Gh @("api", "repos/$full/milestones?state=all", "--jq", ".[].title"))
foreach ($m in $data.milestones) {
    if ($postojeci -notcontains $m.title) {
        Run-Gh @("api", "-X", "POST", "repos/$full/milestones", "-f", "title=$($m.title)",
                 "-f", "due_on=$($m.due_on)", "-f", "description=$($m.description)") | Out-Null
    }
}
Write-Host "4/5 Labele ($($data.labels.Count)) i milestoneovi ($($data.milestones.Count)) postavljeni."

# --- 5. issueji ---
$broj = [int]((Run-Gh @("api", "repos/$full/issues?state=all&per_page=1", "--jq", "length")) | Select-Object -Last 1)
if ($broj -gt 0) { throw "Repozitorij već ima issueje — prekidam da ne nastanu duplikati." }

$tmp = [System.IO.Path]::GetTempFileName()
$utf8 = New-Object System.Text.UTF8Encoding $false
foreach ($i in $data.issues) {
    [System.IO.File]::WriteAllText($tmp, $i.body, $utf8)
    $ghArgs = @("issue", "create", "-R", $full, "--title", $i.title, "--body-file", $tmp, "--milestone", $i.milestone)
    foreach ($lab in $i.labels) { $ghArgs += @("--label", $lab) }
    $url = ((Run-Gh $ghArgs) | Select-Object -Last 1).ToString().Trim()   # https://github.com/<user>/<repo>/issues/<broj>
    $n = [int]($url -split "/")[-1]
    Write-Host ("   #{0,-3} {1}" -f $n, $i.title)
    Dodijeli $i $n
}
Remove-Item $tmp -ErrorAction SilentlyContinue

Write-Host "5/5 Stvoreno $($data.issues.Count) issueja." -ForegroundColor Green
Write-Host ""
Write-Host "Sljedeće:" -ForegroundColor Cyan
Write-Host " - Rafael i Antonio prihvaćaju pozivnicu (e-mail ili https://github.com/$full/invitations)"
Write-Host " - zatim ponovno pokreni ovu skriptu s -SamoDodijeli da im se dodijele issueji"
Write-Host " - Settings -> Branches: zaštiti main (obavezan Pull Request i 1 odobrenje)"
Write-Host " - Projects -> New project (Board) i dodaj issueje"
Write-Host "Repozitorij: https://github.com/$full"
