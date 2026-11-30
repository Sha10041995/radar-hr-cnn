# Full reproduction on Windows: preprocessing, training, controls, ablations, analyses and figures.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "src")
$steps = @(
  @("test_dsp_synthetic.py"),
  @("build_windows.py", "../data/extracted"),
  @("train.py", "--tag", "cnn_all"),
  @("evaluate.py", "cnn_all"),
  @("train.py", "--tag", "ctrl_shuffled", "--shuffle-labels", "--max-folds", "3"),
  @("train.py", "--channels", "2", "--tag", "abl_disp"),
  @("train.py", "--channels", "0", "--tag", "abl_pulse"),
  @("train.py", "--channels", "1", "--tag", "abl_hs"),
  @("train.py", "--channels", "0,1", "--tag", "abl_pulse_hs"),
  @("analysis_extra.py"),
  @("make_tables.py"),
  @("stats_cost.py"),
  @("fig_paper.py", "cnn_all"),
  @("fig_graphical_abstract.py", "cnn_all")
)
foreach ($s in $steps) {
  Write-Host ">> python $($s -join ' ')"
  & python @s
  if ($LASTEXITCODE -ne 0) { throw "step failed: $($s -join ' ')" }
}
