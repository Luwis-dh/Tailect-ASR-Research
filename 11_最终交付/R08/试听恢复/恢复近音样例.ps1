$ErrorActionPreference = 'Stop'
$project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..')).Path
$store = Join-Path $env:LOCALAPPDATA 'Tailect\R08\实测原声'
New-Item -ItemType Directory -Force -Path $store | Out-Null
$file = Join-Path $store 'listen-old8.private.zip'
if (!(Test-Path -LiteralPath $file)) {
    if ($file -notmatch '^[a-zA-Z]:\\') { throw '本机路径须使用盘符。' }
    $path = '/' + $file.Substring(0,1).ToLowerInvariant() + $file.Substring(2).Replace('\','/')
    if (Test-Path -LiteralPath ($file+'.part')) { throw '发现未完成的副本，请先核对并保留旧件。' }
    Push-Location -LiteralPath $project
    try {
        & pwsh -NoProfile -ExecutionPolicy Bypass -File .\09_运行状态与恢复\ad.ps1 get R08/tables/listen-old8.private.zip $path
        if ($LASTEXITCODE) { throw '未能从已绑定实例取回原档。' }
    } finally { Pop-Location }
}
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLowerInvariant() -ne '8c8daed67fceadf480d9ec2050eda10cb3f97af2d5d4aa0d1894901eec8f5252') { throw '压缩包摘要不一致，请核对原档。' }
& python -B -X utf8 (Join-Path $PSScriptRoot '恢复近音样例.py')
if ($LASTEXITCODE) { throw '样例校验失败，未覆盖不一致的旧件。' }
