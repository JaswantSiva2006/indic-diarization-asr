set -x
pip install -q dover-lap 2>&1 | tail -1
cd $CODE
D=$(dirname "$(find $IN -path "*/nemotron/*.rttm" | head -1)"); R=$(dirname $D)
ls $R; for s in pyannote-3.1 pyannote-community1 nemotron; do echo $s $(ls $R/$s/*.rttm | wc -l); done
python combine.py $W/rttm/doverlap $R/pyannote-community1 $R/nemotron $R/pyannote-3.1
ls $W/rttm/doverlap | wc -l
