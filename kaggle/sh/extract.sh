pip install -q -U "yt-dlp[default]" deno gdown 2>&1 | tail -1
export PATH=$(dirname $(which python)):$PATH
mkdir -p $W/data
python -c "import gdown;gdown.download(id='1Ijs1IWypIY2GAjpNUKV2XNZY6o7dFvSm', output='$W/data/youtube_segments.csv', quiet=True)"
python $CODE/extract_audio.py --csv $W/data/youtube_segments.csv --out $W/audio --workers 12
