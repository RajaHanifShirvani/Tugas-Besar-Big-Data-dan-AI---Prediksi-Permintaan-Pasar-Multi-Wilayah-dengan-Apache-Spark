# Menyiapkan lingkungan & menjalankan pipeline di Windows dalam satu perintah.
# Pemakaian (dari folder proyek, di PowerShell):
#   powershell -ExecutionPolicy Bypass -File run_windows.ps1
#   powershell -ExecutionPolicy Bypass -File run_windows.ps1 -Start 2016-01-01   # periode lebih pendek
#   powershell -ExecutionPolicy Bypass -File run_windows.ps1 -Test               # uji cepat data sintetis
param(
    [string]$Start = "2013-01-01",
    [string]$End = "2017-08-15",
    [string]$Memory = "4g",
    [string]$Sample = "1.0",
    [string]$VenvDir = "C:\venvs\favorita",   # HARUS tanpa spasi (batasan spark-submit.cmd)
    [switch]$Fast,
    [switch]$Test
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if ($VenvDir -match " ") { throw "VenvDir tidak boleh mengandung spasi: $VenvDir" }
if (-not (Get-Command java -ErrorAction SilentlyContinue)) {
    throw "Java tidak ditemukan. Instal JDK 17/21 lalu buka ulang PowerShell."
}
# Spark & pip menulis peringatan ke stderr; jangan anggap itu error fatal
$ErrorActionPreference = "Continue"

$py = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "[setup] membuat virtualenv di $VenvDir"
    python -m venv $VenvDir
    & $py -m pip install --upgrade pip
    & $py -m pip install -r requirements.txt
}

if ($Test) {
    & $py tests\make_sample_data.py data\sample
    & $py run_pipeline.py --data-dir data/sample --start 2017-03-01 --fast --driver-memory 2g
    exit $LASTEXITCODE
}

foreach ($f in "train.csv", "stores.csv", "oil.csv", "holidays_events.csv", "transactions.csv") {
    if (-not (Test-Path "data\raw\$f")) { throw "data\raw\$f tidak ada. Lihat TUTORIAL_MENJALANKAN.md langkah 3." }
}
$argsList = @("run_pipeline.py", "--data-dir", "data/raw", "--start", $Start, "--end", $End,
              "--driver-memory", $Memory, "--sample", $Sample)
if ($Fast) { $argsList += "--fast" }
& $py @argsList 2>&1 | Tee-Object -FilePath outputs_log.txt
