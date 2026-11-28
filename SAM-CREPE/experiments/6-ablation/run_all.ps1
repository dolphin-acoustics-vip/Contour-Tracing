# Reproduces the ablation: SAM-Whistle's fragments (stage A) - the eight runs R0 to R6 (stage B) and their scores.
#
# Run from the repository root, in PowerShell:
#     SAM-CREPE\experiments\6-ablation\run_all.ps1
#     SAM-CREPE\experiments\6-ablation\run_all.ps1 -Outputs <empty folder> (to reproduce somewhere else and compare)
#
# Needs SAM-CREPE\.venv (SAM-CREPE\requirements.txt) and a JDK for stage A (set -JavaHome if it is not the default).
# Every run refuses to start if its folder already exists, so point -Outputs at an empty folder to rerun.

param(
    [string]$Outputs = "$PSScriptRoot\results",
    [string]$JavaHome = 'C:\Program Files\Java\jdk-23'
)
$ErrorActionPreference = 'Stop'
$py = "$PSScriptRoot\..\..\.venv\Scripts\python.exe"
$method = "$PSScriptRoot\..\.." # the method files sit at the top of SAM-CREPE
$evaluation = "$PSScriptRoot\..\evaluation"
$devInputs = (Resolve-Path "$PSScriptRoot\..\..\inputs").Path # the 33 development selections (not the default inputs_sars_T08)

New-Item -ItemType Directory -Force $Outputs | Out-Null
$env:SAM_CREPE_OUTPUTS = (Resolve-Path $Outputs).Path # helpers/paths.py: where every run writes
$env:JAVA_HOME = $JavaHome

function Invoke-Step([string[]]$arguments) {
    & $py @arguments
    if ($LASTEXITCODE -ne 0) { throw "failed: python $($arguments -join ' ')" }
}

# Stage A: SAM-Whistle's graph search on the saved confidence maps, at three minimum lengths (maxgap 50 ms)
foreach ($minlen in 50, 100, 150) {
    Invoke-Step @("$method\get_fragments.py", '--inputs', $devInputs, '--set', "fragment_minlen_ms=$minlen")
}

# Stage B: one step switched on at a time (see README.md, "What was run")
$off = @('--set', 'clean=false', '--set', 'join=false', '--set', 'merge_duplicates=false', '--set', 'extend=false',
         '--set', 'finalise=false', '--set', 'recording_tone_bands=false')
Invoke-Step (@("$method\run.py", '--name', 'R0', '--fragments', 'fragments_minlen150_maxgap50') + $off)
Invoke-Step (@("$method\run.py", '--name', 'R1', '--fragments', 'fragments_minlen100_maxgap50') + $off)
Invoke-Step @("$method\run.py", '--name', 'R2', '--set', 'join=false', '--set', 'merge_duplicates=false', '--set', 'extend=false', '--set', 'finalise=false')
Invoke-Step @("$method\run.py", '--name', 'R3', '--set', 'join_use_crepe=false', '--set', 'merge_duplicates=false', '--set', 'extend=false', '--set', 'finalise=false')
Invoke-Step @("$method\run.py", '--name', 'R4', '--set', 'merge_duplicates=false', '--set', 'extend=false', '--set', 'finalise=false')
Invoke-Step @("$method\run.py", '--name', 'R4m', '--set', 'extend=false', '--set', 'finalise=false')
Invoke-Step @("$method\run.py", '--name', 'R5', '--set', 'finalise=false')
Invoke-Step @("$method\run.py", '--name', 'R6')

# Scores against the analysts (the only step that reads them), compared with published SAM-Whistle (R0)
Invoke-Step @("$evaluation\evaluate_contours.py", '--root', $env:SAM_CREPE_OUTPUTS, '--sets', 'R0', 'R1', 'R2', 'R3', 'R4', 'R4m', 'R5', 'R6',
              '--reference', 'R0', '--out', 'evaluation.csv')
foreach ($measure in 'sam_point_coverage', 'sam_pieces') {
    Invoke-Step @("$evaluation\compare_runs.py", '--csv', "$env:SAM_CREPE_OUTPUTS\evaluation.csv", '--measure', $measure)
}
