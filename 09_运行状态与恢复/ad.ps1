$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot)
$bash='C:\Program Files\Git\bin\bash.exe'
$cli='C:/Users/Administrator/.codex/plugins/cache/autodl-remote-local-marketplace/autodl-remote/0.9.0+codex.20260715093031/bin/autodl-remote'
$binding=Get-Content .autodl-remote.conf
if ($binding[0] -ne 'ACCOUNT="westc-28032"' -or $binding[1] -ne 'REMOTE_ROOT="/root/autodl-tmp/tt_asr_R01"'){throw 'binding'}
$profileInfo=& $bash $cli account show westc-28032
if($profileInfo -notcontains 'port=28032' -or $profileInfo -notcontains 'target=root@connect.westc.seetacloud.com' -or $profileInfo -notcontains 'auth=prompt'){throw 'unexpected target'}
$env:SSH_ASKPASS_REQUIRE='force'
$env:SSH_ASKPASS='/d/Tailect/天台话ASR自主训练/09_运行状态与恢复/ask.sh'
$env:TT_ENDPOINT='westc-28032'
$env:DISPLAY='localhost:0'
$env:MSYS2_ARG_CONV_EXCL='*'
if ($args[0] -eq 'tunnel'){
 & $bash -c 'exec ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=25 -o StrictHostKeyChecking=yes -o NumberOfPasswordPrompts=1 -N -L 127.0.0.1:6006:127.0.0.1:6006 -p 28032 root@connect.westc.seetacloud.com'
} elseif($args[0] -in 'check','run','script','send','get'){& $bash './09_运行状态与恢复/transport.sh' @args} else {& $bash $cli @args}
exit $LASTEXITCODE

