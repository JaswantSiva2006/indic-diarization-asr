cd $CODE
python diarize.py --backend pyannote-community1 --audio-dir $AUDIO --out-dir $W/rttm/pyannote-community1
python diarize.py --backend pyannote-3.1 --audio-dir $AUDIO --out-dir $W/rttm/pyannote-3.1
ls $W/rttm/*/ | head; ls $W/rttm/pyannote-3.1 | wc -l
