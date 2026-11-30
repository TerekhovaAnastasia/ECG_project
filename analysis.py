"""Воспроизводимый анализ обезличенных сканов ЭКГ. Запуск: python analysis.py"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import signal as sig

from digitize import extract

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
CFG = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
REF = json.loads((ROOT / 'input/reference.json').read_text(encoding='utf-8'))


def pitch(image, axis):
    f, psd = sig.periodogram(image, axis=axis, nfft=8192, window='hann')
    power = psd.mean(axis=1-axis)
    low, high = CFG['grid_pitch_search_px']
    bins = np.flatnonzero((f >= 1/high) & (f <= 1/low))
    return 1/f[bins[np.argmax(power[bins])]]


def bandpass(fs):
    return sig.butter(CFG['butter_prototype_order'], CFG['filter_band_Hz'],
                      btype='bandpass', fs=fs, output='sos')


def detect(x, fs):
    """Нормированная корреляция с моделью QRS и уточнение вершины."""
    radius = round(.085*fs)
    t = np.arange(-radius, radius+1)/fs
    model = (np.exp(-.5*(t/.012)**2) - .30*np.exp(-.5*((t-.032)/.016)**2)
             - .12*np.exp(-.5*((t+.027)/.013)**2))
    model -= model.mean()
    window = np.ones(len(model))
    energy = np.convolve(x*x, window, 'same') - np.convolve(x,window,'same')**2/len(model)
    score = np.correlate(x, model, 'same') / (
        np.linalg.norm(model)*np.sqrt(np.maximum(energy,1.e-12)))
    # Амплитудный порог отсеивает похожие по форме слабые колебания.
    eligible = (x > CFG['min_peak_mV']) & (score >= CFG['correlation_threshold'])
    peaks, _ = sig.find_peaks(np.where(eligible, score, 0.), height=CFG['correlation_threshold'],
                              distance=round(fs*CFG['peak_min_distance_s']))
    r = round(.025*fs)
    return np.array([max(0,i-r)+np.argmax(x[max(0,i-r):i+r+1]) for i in peaks], dtype=int), score


def validate(peaks, ref, fs, n):
    """One-to-one event matching. All times use the first crop column as zero."""
    ref = np.asarray(ref, dtype=int)
    candidates = sorted((abs(p-r), i, j) for i,p in enumerate(peaks)
                        for j,r in enumerate(ref) if abs(p-r) <= CFG['ref_tolerance_s']*fs)
    matched_p, matched_r, err = set(), set(), []
    for dist,i,j in candidates:
        if i not in matched_p and j not in matched_r:
            matched_p.add(i)
            matched_r.add(j)
            err.append(1000*dist/fs)
    negative = false_windows = 0
    width = round(.20*fs)
    for start in range(0,n-width+1,width):
        if np.any((ref >= start-CFG['ref_tolerance_s']*fs) & (ref < start+width+CFG['ref_tolerance_s']*fs)):
            continue
        negative += 1
        false_windows += int(np.any((peaks>=start) & (peaks<start+width)))
    return dict(tp=len(err),fp=len(peaks)-len(err),fn=len(ref)-len(err),
                err_ms=err,negative_windows=negative,false_windows=false_windows)


def fourier(x, fs, window='hann', nfft=None):
    n = len(x)
    w = sig.get_window(window,n)
    coeff = np.fft.rfft((x-np.mean(x))*w,n=nfft)
    f = np.fft.rfftfreq(n if nfft is None else nfft,1/fs)
    amplitude = 2*np.abs(coeff)/w.sum()
    amplitude[0] *= .5
    if (n if nfft is None else nfft) % 2 == 0:
        amplitude[-1] *= .5
    return f,amplitude,np.angle(coeff)


def spectrum(x,fs):
    f, amp, phase = fourier(x,fs)
    pk,_=sig.find_peaks(amp,distance=max(1,round(.55/(f[1]-f[0]))))
    pk=pk[(f[pk]>=.5)&(f[pk]<=40)]
    top=pk[np.argsort(amp[pk])[-3:][::-1]]
    fw,psd=sig.welch(x,fs,nperseg=512,noverlap=256,window='hann')
    cum=np.cumsum(psd)/sum(psd)
    edges=fw[np.searchsorted(cum,[.025,.975])]
    return f,amp,phase,top,fw,psd,edges


def frames(x,fs):
    width, hop = round(2*fs),round(fs)
    result=[]
    for start in range(0,len(x)-width+1,hop):
        f,p=sig.periodogram(x[start:start+width],fs,window='hann',detrend='linear')
        p1=sum(p[(f>=.7)&(f<=35)])
        p2=sum(p[f>=40])
        result.append(((start+(width-1)/2)/fs,10*np.log10(p1/p2)))
    return np.array(result)


def kalman(rr):
    state,p = rr[0],CFG['kalman_r_s2']
    out=[]
    for obs in rr:
        p += CFG['kalman_q_s2']
        k=p/(p+CFG['kalman_r_s2'])
        state += k*(obs-state)
        p *= 1-k
        out.append(state)
    return np.array(out)


def radix2(x):
    x=np.asarray(x,dtype=complex)
    if len(x)==0 or len(x)&(len(x)-1):
        raise ValueError('Для radix-2 нужна длина, равная степени двойки')
    if len(x)==1:
        return x.copy()
    even,odd=radix2(x[::2]),radix2(x[1::2])
    rot=np.exp(-2j*np.pi*np.arange(len(odd))/len(x))*odd
    return np.r_[even+rot,even-rot]


def synthetic():
    fs=200.
    t=np.arange(16*int(fs))/fs
    ref=np.round(np.arange(.5,15.8,.72)*fs).astype(int)
    clean=np.zeros_like(t)
    for center in ref/fs:
        for amp,offset,sigma in [(.09,-.16,.032),(-.1,-.025,.012),(.95,0,.012),
                                 (-.23,.032,.014),(.18,.21,.055)]:
            clean += amp*np.exp(-.5*((t-center-offset)/sigma)**2)
    rng=np.random.default_rng(CFG['seed'])
    noisy=clean+.15*np.sin(2*np.pi*.22*t)+.07*np.sin(2*np.pi*50*t)+rng.normal(0,.045,len(t))
    clean=clean-clean.mean()
    noisy=noisy-noisy.mean()
    y=sig.sosfiltfilt(bandpass(fs),noisy)
    pp,_=detect(y,fs)
    quality=lambda z: float(10*np.log10(np.sum(clean**2)/np.sum((clean-z)**2)))
    return t,clean,noisy,y,ref,pp,dict(before=quality(noisy),after=quality(y),
                                       **validate(pp,ref,fs,len(t)))


def read_record(key):
    image=np.asarray(Image.open(ROOT/'input'/f'{key}.png').convert('L'))
    gx,gy=pitch(image,1),pitch(image,0)
    fs=CFG['paper_speed_mm_s']*gx
    row=extract(image,CFG['records'][key]['strict_tracing'])
    x=(np.median(row)-row)/(gy*CFG['gain_mm_mV'])
    y=sig.sosfiltfilt(bandpass(fs),x)
    peaks,score=detect(y,fs)
    rr=np.diff(peaks)/fs
    t=np.arange(len(y))/fs
    spec=spectrum(x,fs)
    f,amp,phase,top,fw,psd,edges=spec
    frame=frames(x,fs)
    check=validate(peaks,REF[key],fs,len(y))
    coeff=np.fft.fft(x)
    sym=np.max(np.abs(coeff[1:]-np.conj(coeff[:0:-1])))
    fast_error=np.max(np.abs(radix2(x[:1024])-np.fft.fft(x[:1024])))
    summary=dict(record=key,N=len(y),fs=fs,gx=gx,gy=gy,T=len(y)/fs,df=fs/len(y),
                 count=len(peaks),mean_rr=rr.mean(),bpm=60/rr.mean(),
                 printed_bpm=CFG['records'][key]['printed_bpm'],
                 top_Hz=f[top].tolist(),top_mV=amp[top].tolist(),top_rad=phase[top].tolist(),
                 band_Hz=edges.tolist(),frame_med_db=np.median(frame[:,1]),
                 sym_error=sym,fft_error=fast_error,**check)
    summary['review'] = bool(summary['frame_med_db'] < CFG['review_band_ratio_db'] or
                             abs(summary['bpm']-summary['printed_bpm']) > CFG['review_print_difference_bpm'])
    return dict(summary=summary,image=image,row=row,x=x,y=y,peaks=peaks,score=score,rr=rr,
                t=t,frame=frame,spec=spec,kalman=kalman(rr))


def run():
    OUT.mkdir(exist_ok=True)
    records={key:read_record(key) for key in CFG['records']}
    events={}
    for key,r in records.items():
        np.savetxt(OUT/f'{key}_signal.csv',np.c_[r['t'],r['x'],r['y'],r['score']],
                   delimiter=',',header='time_s,digitized_mV,filtered_mV,correlation',comments='',fmt='%.8f')
        np.savetxt(OUT/f'{key}_frames.csv',r['frame'],delimiter=',',comments='',
                   header='frame_center_s,band_ratio_dB',fmt='%.8f')
        events[key]=[dict(sample=int(i),time_s=float(r['t'][i]),
                          rr_s=None if j==0 else float(r['rr'][j-1])) for j,i in enumerate(r['peaks'])]
    (OUT/'events.json').write_text(json.dumps(events,indent=2),encoding='utf-8')
    stats=dict(records=[r['summary'] for r in records.values()],synthetic=synthetic()[-1])
    (OUT/'metrics.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    return records

if __name__=='__main__':
    for record in run().values():
        s=record['summary']
        print(f"{s['record']}: {s['count']} пиков, {s['bpm']:.1f} уд/мин, TP/FP/FN = {s['tp']}/{s['fp']}/{s['fn']}")
