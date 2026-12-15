set -eu
source env.sh
/root/miniconda3/bin/python -m venv --system-site-packages venv
python -m pip install --timeout 20 --retries 2 --disable-pip-version-check --no-cache-dir transformers==4.57.6 accelerate==1.12.0 nagisa==0.2.11 soynlp==0.0.493 librosa==0.11.0 soundfile sox rapidfuzz 
python -c 'from qwen_asr import Qwen3ASRModel; import torch; print(torch.cuda.is_available())'
python -m pip freeze --all | grep -E '^[a-zA-Z0-9_.-]+==' > state/packages.txt
echo '[DONE]'
