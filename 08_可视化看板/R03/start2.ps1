$ErrorActionPreference='Stop'
$occupied=Get-NetTCPConnection -LocalPort 6016 -State Listen -ErrorAction SilentlyContinue
if($occupied){throw "6016 already in use. Check listener.pid and do not stop other services."}
$python=(Get-Command python.exe).Source
$service=Start-Process -FilePath $python -ArgumentList @('-B','-X','utf8','-u','server2.py') -WorkingDirectory $PSScriptRoot -RedirectStandardOutput (Join-Path $PSScriptRoot 'server2.log') -RedirectStandardError (Join-Path $PSScriptRoot 'server2.err') -WindowStyle Hidden -PassThru
$service.Id
