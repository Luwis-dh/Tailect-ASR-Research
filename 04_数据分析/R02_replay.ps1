$ErrorActionPreference='Stop'
$src='E:\项目\sites\taizhou-kaijia-listen\dist\audio\taizhou_kaijia.wav'
if ((Get-FileHash -LiteralPath $src).Hash -ne '1b200628d5746023df4abc915f943b17459591e59f785815224ce0b26f2eebca'){throw 'history source'}
& ffmpeg -nostdin -n -v error -ss 5 -t 5 -i $src -af 'volume=-6dB,alimiter=limit=0.89' -c:a pcm_s16le "$PSScriptRoot\R02_slow.wav"
if($LASTEXITCODE){throw 'ffmpeg'}