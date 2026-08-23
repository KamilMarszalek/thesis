<#
.SYNOPSIS
    Runs every phase of the thesis pipeline end to end, in order.

.DESCRIPTION
    PowerShell counterpart of run_parity_pipeline.sh, extended with the volume-profile
    stages and the phase-3 walk-forward.

    Feature building and alignment always produce BOTH variants, because align_feature_sets
    needs both to trim them to a common index - comparing a baseline scored on more rows than
    the volume-profile variant would not be a comparison. Everything downstream of alignment
    runs for the variant named by -Variant.

.PARAMETER Variant
    Which feature set to carry through labels, training and evaluation.
    baseline = the frozen 21-feature set; vp = baseline plus volume-profile features.

.PARAMETER From
    Start at this stage and run everything after it. Earlier stages are skipped, not re-run.

.PARAMETER Only
    Run just this one stage.

.PARAMETER Symbols
    Restrict training and evaluation to these symbols. Omit for all of them.

.PARAMETER SkipDownload
    Skip both download stages regardless of -From.

.PARAMETER DryRun
    Print the stages and commands without executing anything.

.PARAMETER Tag
    Suffix for every label and artifact directory, so an experiment cannot overwrite the
    frozen baseline. Required in practice for anything that is not the frozen configuration.

.PARAMETER LearningRate
    Override the frozen learning rate for both the single-split and walk-forward training.

.PARAMETER Patience
    Override the frozen early-stopping patience.

.PARAMETER Device
    auto (default), cuda or cpu. 'cuda' fails fast when torch reports no GPU, instead of
    silently training on the CPU for hours - which is exactly how a whole walk-forward run
    was spent before anyone read the log.

.PARAMETER LabelThreshold
    Log return a bar must exceed to be labelled positive. 0 is the frozen setting; 0.01
    labels only moves above one percent, which raises the signal-to-noise of the label.

.PARAMETER LogFile
    Transcript of the whole run, including child-process output. Appended, never
    truncated - a multi-hour run's log is not worth losing to the next invocation.

.PARAMETER NoLog
    Run without writing a transcript.

.EXAMPLE
    .\run_pipeline.ps1 -DryRun
    See what would run, in order, without touching anything.

.EXAMPLE
    .\run_pipeline.ps1 -From profiles -Variant vp
    Data is already downloaded and preprocessed; build profiles onward for the VP variant.

.EXAMPLE
    .\run_pipeline.ps1 -From walkforward -Symbols BTCUSDT-1h
    Re-run only the phase-3 evaluation, for one symbol.
#>

[CmdletBinding()]
param(
    [ValidateSet('baseline', 'vp')]
    [string]$Variant = 'baseline',

    [string]$From = 'download',

    [string]$Only,

    [string[]]$Symbols,

    [switch]$SkipDownload,

    [switch]$DryRun,

    [string]$Tag,

    [double]$LearningRate,

    [int]$Patience,

    [ValidateSet('auto', 'cuda', 'cpu')]
    [string]$Device = 'auto',

    [double]$LabelThreshold,

    [string]$LogFile = 'log.txt',

    [switch]$NoLog
)

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot

# torch.onnx export writes non-ASCII to stdout and dies on the default Windows console
# codepage. Every child process inherits this.
$env:PYTHONIOENCODING = 'utf-8'

$Stages = @(
    'download'
    'aggtrades'
    'preprocess'
    'validate'
    'profiles'
    'features'
    'align'
    'labels'
    'train'
    'export'
    'parity'
    'backtest'
    'crosscheck'
    'walkforward'
    'select'
    'aggregate'
    'plots'
)

if ($Only) {
    if ($Stages -notcontains $Only) {
        throw "Unknown stage '$Only'. Valid stages: $($Stages -join ', ')"
    }
}
if ($Stages -notcontains $From) {
    throw "Unknown stage '$From'. Valid stages: $($Stages -join ', ')"
}

$FromIndex = [array]::IndexOf($Stages, $From)

# Feature and label directories are per variant so the two experiments never overwrite
# each other's data.
$FeaturesBaseline = 'data/features_baseline'
$FeaturesVp = 'data/features_vp'
$AlignedRoot = 'data/features_experiments'

if ($Variant -eq 'vp') {
    $AlignedFeatures = "$AlignedRoot/volume_profile"
    $LabeledDir = 'data/labeled_vp'
    $WalkforwardDir = 'artifacts/walkforward_vp'
    $BundlesDir = 'artifacts/bundles_vp'
    $ModelsDir = 'artifacts/models_vp'
    $ScalersDir = 'artifacts/scalers_vp'
    $BacktestDir = 'artifacts/backtests_vp'
}
else {
    $AlignedFeatures = "$AlignedRoot/baseline"
    $LabeledDir = 'data/labeled'
    $WalkforwardDir = 'artifacts/walkforward'
    $BundlesDir = 'artifacts/bundles'
    $ModelsDir = 'artifacts/models'
    $ScalersDir = 'artifacts/scalers'
    $BacktestDir = 'artifacts/backtests'
}

if ($Tag) {
    foreach ($name in 'LabeledDir', 'WalkforwardDir', 'BundlesDir', 'ModelsDir', 'ScalersDir', 'BacktestDir') {
        Set-Variable -Name $name -Value ("{0}_{1}" -f (Get-Variable -Name $name -ValueOnly), $Tag)
    }
}

# Only forward an override the caller actually set, so an unset switch keeps the frozen value
# rather than passing PowerShell's zero default as a real learning rate.
function Format-Invariant {
    param([double]$Value)
    return $Value.ToString([System.Globalization.CultureInfo]::InvariantCulture)
}

$TrainingOverrides = @()
if ($PSBoundParameters.ContainsKey('LearningRate')) {
    $TrainingOverrides += @('--learning-rate', (Format-Invariant $LearningRate))
}
if ($PSBoundParameters.ContainsKey('Patience')) {
    $TrainingOverrides += @('--patience', $Patience.ToString())
}
if ($Device -ne 'auto') {
    $TrainingOverrides += @('--device', $Device)
}
$LabelOverrides = @()
if ($PSBoundParameters.ContainsKey('LabelThreshold')) {
    $LabelOverrides += @('--threshold', (Format-Invariant $LabelThreshold))
}

$Timings = [System.Collections.Generic.List[object]]::new()

function Test-ShouldRun {
    param([string]$Stage)

    if ($Only) {
        return $Stage -eq $Only
    }
    if ($SkipDownload -and ($Stage -eq 'download' -or $Stage -eq 'aggtrades')) {
        return $false
    }
    return ([array]::IndexOf($Stages, $Stage) -ge $FromIndex)
}

function Invoke-Stage {
    param(
        [string]$Stage,
        [string]$Label,
        [scriptblock]$Action
    )

    if (-not (Test-ShouldRun -Stage $Stage)) {
        Write-Host ("   -- skip [{0}] {1}" -f $Stage, $Label) -ForegroundColor DarkGray
        return
    }

    Write-Host ""
    Write-Host ("==> [{0}] {1}" -f $Stage, $Label) -ForegroundColor Cyan
    $started = Get-Date
    & $Action
    $elapsed = (Get-Date) - $started
    $Timings.Add([pscustomobject]@{
            Stage   = $Stage
            Seconds = [math]::Round($elapsed.TotalSeconds, 1)
        })
}

function Invoke-Native {
    param([string[]]$Command)

    Write-Host ("    $ {0}" -f ($Command -join ' ')) -ForegroundColor DarkGray
    if ($DryRun) {
        return
    }

    $exe = $Command[0]
    $rest = @()
    if ($Command.Count -gt 1) {
        $rest = $Command[1..($Command.Count - 1)]
    }

    # cargo and uv write progress to stderr on success. Under $ErrorActionPreference = 'Stop'
    # PowerShell turns any native stderr line into a terminating NativeCommandError, so a
    # healthy build would abort the pipeline. The exit code is the real verdict.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $exe @rest 2>&1 | ForEach-Object { Write-Host $_ }
    }
    finally {
        $ErrorActionPreference = $previous
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $($Command -join ' ')"
    }
}

function Get-SymbolArgs {
    if ($Symbols) {
        return @('--symbols') + $Symbols
    }
    return @()
}

foreach ($tool in @('uv', 'cargo')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Required tool '$tool' is not on PATH"
    }
}

Write-Host ("Variant: {0}   labeled: {1}   walk-forward: {2}" -f $Variant, $LabeledDir, $WalkforwardDir)
if ($TrainingOverrides -or $LabelOverrides) {
    Write-Host ("Overrides: {0}" -f (($TrainingOverrides + $LabelOverrides) -join ' ')) -ForegroundColor Yellow
}
if ($DryRun) {
    Write-Host "DRY RUN - nothing will be executed" -ForegroundColor Yellow
}

$PipelineStarted = Get-Date

$Transcribing = $false
if (-not $NoLog -and -not $DryRun) {
    Start-Transcript -Path $LogFile -Append | Out-Null
    $Transcribing = $true
    Write-Host ("=== run started {0:yyyy-MM-dd HH:mm:ss}  variant={1}  from={2}{3} ===" -f `
            $PipelineStarted, $Variant, $From, $(if ($Only) { " only=$Only" } else { '' }))
}

try {

Invoke-Stage download 'Download raw klines' {
    Invoke-Native @('uv', 'run', 'python', 'research/scripts/download_data.py')
}

Invoke-Stage aggtrades 'Download aggTrades archives (large; volume profile needs them)' {
    Invoke-Native @('uv', 'run', 'python', 'research/scripts/download_agg_trades.py')
}

Invoke-Stage preprocess 'Preprocess raw -> processed' {
    Invoke-Native @('uv', 'run', 'python', 'research/scripts/preprocess_data.py')
}

Invoke-Stage validate 'Validate processed data' {
    Invoke-Native @('uv', 'run', 'python', 'research/scripts/validate_processed_data.py')
}

Invoke-Stage profiles 'Build rolling volume profiles from aggTrades' {
    Invoke-Native @('uv', 'run', 'python', 'research/scripts/build_volume_profiles.py')
}

Invoke-Stage features 'Build both feature sets (baseline and volume profile)' {
    Invoke-Native @('uv', 'run', 'python', 'research/build_features.py',
        '--output', $FeaturesBaseline)
    Invoke-Native @('uv', 'run', 'python', 'research/build_features.py',
        '--output', $FeaturesVp,
        '--volume-profile-dir', 'data/volume_profile')
}

Invoke-Stage align 'Trim both feature sets to a common index' {
    Invoke-Native @('uv', 'run', 'python', 'research/scripts/align_feature_sets.py',
        '--baseline', $FeaturesBaseline,
        '--volume-profile', $FeaturesVp,
        '--output-root', $AlignedRoot)
}

Invoke-Stage labels "Build labels for the '$Variant' variant" {
    Invoke-Native (@('uv', 'run', 'python', 'research/scripts/build_labels.py',
            '--input', $AlignedFeatures,
            '--output', $LabeledDir) + $LabelOverrides)
}

Invoke-Stage train 'Train the single-split model (phase 1/2 reference)' {
    $command = @('uv', 'run', 'python', 'research/scripts/train_lstm.py',
        '--labeled-dir', $LabeledDir,
        '--models-dir', $ModelsDir,
        '--scalers-dir', $ScalersDir) + (Get-SymbolArgs) + $TrainingOverrides
    Invoke-Native $command
}

Invoke-Stage export 'Export ONNX bundles' {
    $command = @('uv', 'run', 'python', 'research/scripts/export_onnx.py',
        '--labeled-dir', $LabeledDir,
        '--models-dir', $ModelsDir,
        '--scalers-dir', $ScalersDir,
        '--bundles-dir', $BundlesDir) + (Get-SymbolArgs)
    Invoke-Native $command
}

Invoke-Stage parity 'Phase 1: Torch <-> ONNX parity in the Rust engine' {
    # parity.rs falls back to artifacts/bundles when ENGINE_BUNDLE_DIR is unset, so without
    # pointing it at this variant's bundles the VP run would verify the baseline's and pass.
    if ($DryRun) {
        Write-Host "    (one cargo test per bundle in $BundlesDir, via ENGINE_BUNDLE_DIR)" -ForegroundColor DarkGray
        return
    }
    $bundles = Get-ChildItem -Path $BundlesDir -Directory -ErrorAction Stop
    if (-not $bundles) {
        throw "No bundles to verify in $BundlesDir"
    }
    foreach ($bundle in $bundles) {
        $env:ENGINE_BUNDLE_DIR = (Resolve-Path $bundle.FullName).Path
        Write-Host ("    bundle: {0}" -f $bundle.Name) -ForegroundColor DarkGray
        Push-Location engine
        try {
            Invoke-Native @('cargo', 'test', '--locked', '--release', '--test', 'parity', '--', '--ignored')
        }
        finally {
            Pop-Location
            Remove-Item Env:\ENGINE_BUNDLE_DIR -ErrorAction SilentlyContinue
        }
    }
}

Invoke-Stage backtest 'Phase 2: single-window backtest against the baselines' {
    if ($DryRun) {
        Write-Host "    (one cargo run per bundle in $BundlesDir)" -ForegroundColor DarkGray
        return
    }
    $bundles = Get-ChildItem -Path $BundlesDir -Directory -ErrorAction Stop
    foreach ($bundle in $bundles) {
        $data = Join-Path $LabeledDir "$($bundle.Name).parquet"
        if (-not (Test-Path $data)) {
            throw "Bundle $($bundle.Name) has no labeled data at $data"
        }
        Push-Location engine
        try {
            Invoke-Native @('cargo', 'run', '--release', '--locked', '--quiet', '--',
                'backtest',
                '--bundle', "../$BundlesDir/$($bundle.Name)",
                '--data', "../$data",
                '--out', "../$BacktestDir")
        }
        finally {
            Pop-Location
        }
    }
}

Invoke-Stage crosscheck 'Cross-check the engine accounting against Python' {
    Invoke-Native @('uv', 'run', 'python', 'research/scripts/crosscheck_backtest.py',
        '--reports', $BacktestDir,
        '--data', $LabeledDir)
}

Invoke-Stage walkforward 'Phase 3: walk-forward, one model per window' {
    $command = @('uv', 'run', 'python', 'research/scripts/walkforward.py',
        '--labeled-dir', $LabeledDir,
        '--out', $WalkforwardDir) + (Get-SymbolArgs)
    # Earlier stages may have changed the feature contract while leaving complete-looking
    # reports behind. In that case every window must be retrained instead of being skipped.
    if (-not $Only -and $FromIndex -lt [array]::IndexOf($Stages, 'walkforward')) {
        $command += '--force'
    }
    $command += $TrainingOverrides
    Invoke-Native $command
}

Invoke-Stage select 'Pick thresholds on each validation span, score them on its test span' {
    $command = @('uv', 'run', 'python', 'research/scripts/select_thresholds.py',
        '--labeled-dir', $LabeledDir,
        '--out', $WalkforwardDir) + (Get-SymbolArgs)
    Invoke-Native $command
}

Invoke-Stage aggregate 'Flatten every run into one tidy table' {
    Invoke-Native @('uv', 'run', 'python', 'research/scripts/aggregate_results.py',
        '--root', $WalkforwardDir,
        '--feature-set', $Variant)
}

Invoke-Stage plots 'Draw the evaluation figures' {
    Invoke-Native @('uv', 'sync', '--group', 'plots')
    Invoke-Native @('uv', 'run', 'python', 'research/scripts/plot_results.py',
        '--root', $WalkforwardDir,
        '--labeled-dir', $LabeledDir,
        '--out', "$WalkforwardDir/figures")
}

$Total = (Get-Date) - $PipelineStarted

Write-Host ""
if ($Timings.Count -gt 0) {
    $Timings | Format-Table -AutoSize | Out-String | Write-Host
}
Write-Host ("Pipeline finished in {0:n1}s" -f $Total.TotalSeconds) -ForegroundColor Green

}
finally {
    if ($Transcribing) {
        Stop-Transcript | Out-Null
        Write-Host ("Log appended to {0}" -f (Resolve-Path $LogFile).Path) -ForegroundColor DarkGray
    }
}
