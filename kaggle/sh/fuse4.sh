set -x
pip install -q dover-lap 2>&1 | tail -1
cd $CODE
D=$(dirname "$(find $IN -path "*/diarizen/*.rttm" | head -1)"); R=$(dirname $D)
for s in pyannote-3.1 pyannote-community1 nemotron diarizen; do echo $s $(ls $R/$s/*.rttm | wc -l); done
python combine.py $W/rttm/doverlap4 $R/nemotron $R/pyannote-community1 $R/diarizen $R/pyannote-3.1
ls $W/rttm/doverlap4 | wc -l
