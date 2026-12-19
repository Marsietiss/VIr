# VIr 0.5.0: starts the game without the launcher window, in this console, and waits for it to end.
# Started by Play.cmd. -SeriesS: the game sees an Xbox Series S (an Xbox Series X otherwise).
# -Intro keeps the game's intro video.
#
# Read at each start, all in the package's folder: game-dir.txt (configure.cmd writes it), options.ini
# (frame-rate cap, stream budget), bin\vir-settings.env (the release's settings) and then user.env (yours:
# it wins). The shader cache, the game's saves and settings and the log stay in the package's folder too:
# cache\, data\, logs\play.log (written anew at each start).
param([switch]$Intro, [switch]$SeriesS)
$ErrorActionPreference = 'Stop'
$bin = $PSScriptRoot
$here = Split-Path -Parent $bin

$exe = Join-Path $bin 'vir.exe'
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw "no ${exe}: unzip the whole package again" }
$gameFile = Join-Path $here 'game-dir.txt'
if (-not (Test-Path $gameFile)) { throw 'no game-dir.txt: run configure.cmd first' }
$gameDir = (Get-Content $gameFile -TotalCount 1).Trim()
$title = Join-Path $gameDir 'game_scarlett_master.exe'
if (-not (Test-Path $title)) { throw "no game at ${title}: run configure.cmd again" }

# options.ini: `key = value` lines, `;` starts a comment. A key left out keeps the value below.
$ini = Join-Path $here 'options.ini'
$opt = @{ frame_rate = 'uncap'; stream_budget = 'default' }
if (Test-Path $ini) {
    foreach ($line in Get-Content $ini) {
        $t = ($line -replace '[;#].*$', '').Trim()
        if (-not $t) { continue }
        $k, $v = $t -split '=', 2 | ForEach-Object { $_.Trim().ToLowerInvariant() }
        if ($null -eq $v -or -not $opt.ContainsKey($k)) { Write-Warning "${ini}: skipped, not an option of this version: $line"; continue }
        $opt[$k] = $v
    }
}
if ($opt['frame_rate'] -notin '30', '40', '60', 'uncap') {
    throw "${ini}: frame_rate is 30, 40, 60 or uncap, not $($opt['frame_rate'])"
}
if ($opt['stream_budget'] -notmatch '^(default|[1-9][0-9]{0,6})$') {
    throw "${ini}: stream_budget is default or a number of MB (as 2000), not $($opt['stream_budget'])"
}

# NAME=value lines, taken as written (nothing in them is run); `#` or `;` starts a comment line. An empty
# value takes the variable away.
function Read-EnvFile([string]$Path, [string]$Name) {
    foreach ($line in Get-Content -LiteralPath $Path) {
        $text = $line.Trim()
        if (-not $text -or $text -match '^[#;]') { continue }
        if ($text -notmatch '^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') {
            Write-Warning "${Name}: skipped, not NAME=value: $line"
            continue
        }
        $key = $Matches[1]
        $value = $Matches[2]
        if ($value -match '^"(.*)"$' -or $value -match "^'(.*)'$") { $value = $Matches[1] }
        if ($value) { Set-Item -LiteralPath "env:$key" -Value $value }
        elseif (Test-Path -LiteralPath "env:$key") { Remove-Item -LiteralPath "env:$key" }
    }
}

# Only the settings named here and in the two files: none taken over from the shell this is started in.
Get-ChildItem env:LARP_*, env:VIR_* -ErrorAction SilentlyContinue | ForEach-Object { Remove-Item "env:$($_.Name)" }
$settings = Join-Path $bin 'vir-settings.env'
if (-not (Test-Path -LiteralPath $settings -PathType Leaf)) { throw "no ${settings}: unzip the whole package again" }
Read-EnvFile $settings 'vir-settings.env'
$env:LARP_CACHE_DIR = Join-Path $here 'cache'
$env:LARP_DATA_DIR = Join-Path $here 'data'
$env:LARP_DLSS_PATH = Join-Path $bin 'dlss'
$env:LARP_FSR_PATH = Join-Path $bin 'fsr'
$env:LARP_SHADER_REPLACE = Join-Path $bin 'shader-replace'
$env:LARP_FRAME_RATE = $opt['frame_rate']

$logs = Join-Path $here 'logs'
New-Item -ItemType Directory -Force $env:LARP_CACHE_DIR, $env:LARP_DATA_DIR, $logs | Out-Null
$log = Join-Path $logs 'play.log'
Set-Location $here

# Your own settings: user.env beside options.ini. No zip carries it, so an update never replaces it. It is
# read after the release's settings, so what it sets wins. A mistake in it is reported and the game starts
# all the same.
$userEnv = Join-Path $here 'user.env'
if (Test-Path -LiteralPath $userEnv -PathType Leaf) {
    Write-Host "user.env: $userEnv"
    try { Read-EnvFile $userEnv 'user.env' } catch { Write-Warning "user.env: $($_.Exception.Message) The game starts all the same." }
}

$args_ = @('run', "`"$title`"", '--execute')
if ($SeriesS) { $args_ += @('--console', 'series-s') }
if ($opt['stream_budget'] -ne 'default') { $args_ += @('--stream-budget', $opt['stream_budget']) }
$args_ += '--'
if (-not $Intro) { $args_ += '-skipToIIS' }
Write-Host 'VIr 0.5.0 - based on LarpCity'
Write-Host "game: $title, as an Xbox Series $(if ($SeriesS) { 'S' } else { 'X' })"
Write-Host "options.ini: frame rate $($opt['frame_rate']), stream budget $($opt['stream_budget'])"
Write-Host "log:  $log"
Write-Host 'The first start translates and builds the shaders: several minutes at the first screen. Let it finish.'
$p = Start-Process -FilePath $exe -ArgumentList $args_ -NoNewWindow -PassThru `
    -RedirectStandardOutput $log -RedirectStandardError "$log.err"
$null = $p.Handle
$p.WaitForExit()
Get-Content "$log.err" | Add-Content $log
Remove-Item -LiteralPath "$log.err"
Write-Host "exit $($p.ExitCode)"
exit $p.ExitCode
