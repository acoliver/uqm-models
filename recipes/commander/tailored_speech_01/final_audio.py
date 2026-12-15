from pathlib import Path
import json, numpy as np, aud, os, sys
D=Path(__file__).parent;from scipy.signal import correlate,correlation_lags
voice=os.environ.get('UQM_VOICE_FILE');rate=16000
if not voice:raise SystemExit('Set UQM_VOICE_FILE to the externally supplied Commander OGG')
def samples(path):return np.asarray(aud.Sound(str(path)).rechannel(aud.CHANNELS_MONO).resample(rate,True).data(),dtype=np.float64).reshape(-1)
a=samples(voice);b=samples(D/'Commander_Speaking.mp4');c=correlate(b,a,mode='full',method='fft');delay=int(correlation_lags(len(b),len(a))[np.argmax(c)]);den=np.sqrt((a*a).sum()*(b*b).sum());r={'source_samples':len(a),'movie_samples':len(b),'check_rate':rate,'source_seconds':len(a)/rate,'decoded_movie_audio_seconds':len(b)/rate,'best_offset_ms':delay*1000/rate,'waveform_correlation':float(np.max(c)/den)};print(r,flush=True);assert abs(delay)<rate/24 and r['waveform_correlation']>.92;(D/'audio_check.json').write_text(json.dumps(r,indent=2))
