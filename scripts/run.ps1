# PowerShell entry point. Keep paths and every argument separate, including spaces.
$ErrorActionPreference = 'Stop'
$runner = Join-Path $PSScriptRoot 'session.py'
$bundled = Join-Path $HOME '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
$probe = 'import sys, PIL.Image, numpy; sys.exit(int(sys.version_info < (3,9)))'
$candidates = @($bundled)
foreach ($name in 'python3', 'python', 'py') {
    $cmd = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd -and $cmd.Source -notmatch '\\Microsoft\\WindowsApps\\') { $candidates += $cmd.Source }
}
foreach ($exe in $candidates) {
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { continue }
    # Prefer the bundled libraries even if another project set PYTHONPATH.
    # Keep the environment as a fallback for user-managed installations.
    foreach ($isolated in $true, $false) {
        $flags = @('-B', '-X', 'utf8')
        if ($isolated) { $flags = @('-E') + $flags }
        try {
            & $exe @flags -c $probe 2>$null
            if ($LASTEXITCODE -ne 0) { continue }
        } catch { continue }
        & $exe @flags $runner @args
        exit $LASTEXITCODE
    }
}
throw 'Need Python 3.9+, Pillow and NumPy. Use load_workspace_dependencies and invoke scripts/session.py with the reported Python executable.'
