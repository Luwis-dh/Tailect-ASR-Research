# Replace only our own identified 6016 listener. Never touch the 6006 tunnel or other services.
param([Parameter(Mandatory=$true)][int]$Expected)
$ErrorActionPreference='Stop'
$listener=Get-NetTCPConnection -State Listen -LocalPort 6016
if(@($listener).Count -ne 1 -or $listener.LocalAddress -ne '127.0.0.1' -or $listener.OwningProcess -ne $Expected){throw 'listener ownership does not match'}
$record=[int](Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'listener.pid'))
$owner=Get-CimInstance Win32_Process -Filter "ProcessId=$Expected"
if($record -ne $Expected -or $owner.Name -ne 'python.exe' -or $owner.CommandLine -notmatch ' -B -X utf8 -u server2\.py$'){throw 'not our v2 listener'}
$check=Join-Path $PSScriptRoot 'check3.py'
python -B -X utf8 $check
if($LASTEXITCODE -ne 0){throw 'test failed'}
$client=Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:6016/listen'
$htmlPath=Join-Path $PSScriptRoot 'listen2.html'
$bytes=$client.RawContentStream.ToArray()
if([Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)) -ne (Get-FileHash -LiteralPath $htmlPath).Hash){throw 'unexpected v2 HTML'}
if((Get-Process -Id $Expected).StartTime -ne $owner.CreationDate -and [Math]::Abs(((Get-Process -Id $Expected).StartTime-$owner.CreationDate).TotalSeconds) -gt .01){throw 'pid was reused'}
Stop-Process -Id $Expected -ErrorAction Stop
Wait-Process -Id $Expected -Timeout 8 -ErrorAction SilentlyContinue
& (Join-Path $PSScriptRoot 'start3.ps1')
Start-Sleep -Seconds 1
python -B -X utf8 $check --live
if($LASTEXITCODE -ne 0){throw 'live test failed'}
