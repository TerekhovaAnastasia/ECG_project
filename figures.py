"""Графики для отчёта и ноутбука. Частоты указаны в Гц, амплитуда в мВ."""
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal as sig
from analysis import CFG, REF, bandpass, fourier, synthetic

NAVY='#142a48'
TEAL='#087c80'
VIOLET='#734caa'
RUST='#b44b2c'
GRAY='#687889'
COLORS=[TEAL,VIOLET,RUST]
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'font.family':'DejaVu Sans',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a7b4c1',
                     'text.color':NAVY,'axes.labelcolor':NAVY,'xtick.color':GRAY,'ytick.color':GRAY,
                     'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'none',
                     'lines.linewidth':1.1, 'legend.frameon':False,'axes.titlelocation':'left'})

def decorate(ax,xlabel,ylabel):
    ax.set(xlabel=xlabel,ylabel=ylabel)
    ax.grid(axis='y',alpha=.16)
    ax.set_axisbelow(True)

def strip_detail(records):
    fig,axes=plt.subplots(2,1,figsize=(9,3.35),layout='constrained')
    for ax,key,left,right in zip(axes,['A','B'],[650,45],[890,185]):
        r=records[key]
        ax.imshow(r['image'][:,left:right],cmap='gray',aspect='auto',extent=(left-.5,right-.5,r['image'].shape[0]-.5,-.5))
        xx=np.arange(left,right)
        ax.plot(xx,r['row'][left:right],c=TEAL,lw=1.7,label='Трассировка')
        for loc in r['peaks'][(r['peaks']>=left)&(r['peaks']<right)]:
            ax.axvline(loc,ls='--',c=RUST,lw=1.2)
        for loc in REF[key]:
            if left<=loc<right: ax.axvline(loc,ls=':',c=VIOLET,lw=2)
        ax.set_ylabel('Строка, пикс.')
        ax.set_title('Фрагмент '+key)
    axes[-1].set_xlabel('Столбец исходной полосы, пикс.')
    return fig

def rhythms(records):
    fig,axes=plt.subplots(3,1,figsize=(9,4.45),sharex=True,layout='constrained')
    for ax,(k,r) in zip(axes,records.items()):
        ax.plot(r['t'],r['y'],c=NAVY,lw=.9)
        p=r['peaks']
        ax.scatter(r['t'][p],r['y'][p],s=13,c=TEAL,zorder=3)
        ax.set(ylim=(-.45,1.05),xlim=(0,10),yticks=[0,.5,1])
        decorate(ax,'',f'{k}  ·  мВ')
    axes[-1].set_xlabel('Время от начала фрагмента, с')
    return fig

def spectra(r):
    f,a,phase,top,fw,p,edges=r['spec']
    fig,axes=plt.subplots(3,1,figsize=(9,4.95),layout='constrained')
    ax=axes[0];ax.plot(f,a,c=TEAL);ax.scatter(f[top],a[top],c=RUST,s=20,zorder=3)
    ax.set(xlim=(0,32),title='Амплитудный спектр с окном Ханна');decorate(ax,'','мВ')
    ax=axes[1];mask=(a>.10*a.max())&(f<=32)
    ax.scatter(f[mask],phase[mask],s=5,c=VIOLET);ax.set(xlim=(0,32),ylim=(-3.5,3.5),yticks=[-3,0,3],
            title='Фаза относительно начала фрагмента, показаны бины выше 10% максимальной амплитуды');decorate(ax,'Частота, Гц','рад')
    ax=axes[2];ax.semilogy(fw,p,c=NAVY);ax.axvspan(*edges,alpha=.10,color=TEAL)
    ax.set(xlim=(0,fw[-1]),title='Спектральная плотность мощности по Уэлчу и центральные 95% мощности');decorate(ax,'Частота, Гц','мВ²/Гц')
    return fig

def windows():
    fig,axes=plt.subplots(1,2,figsize=(9,2.9),layout='constrained')
    fs=200
    t=np.arange(400)/fs
    for window,label,c in [('boxcar','Прямоугольное',RUST),('hann','Ханна',TEAL)]:
        f,a,_=fourier(np.cos(2*np.pi*6.25*t),fs,window,4096)
        axes[0].plot(f,20*np.log10(np.maximum(a,1.e-5)),label=label,c=c)
    axes[0].set(xlim=(2,12),ylim=(-75,4),title='Тон 6,25 Гц между бинами')
    axes[0].legend(fontsize=8);decorate(axes[0],'Частота, Гц','дБ от 1 мВ')
    for T,nfft,c in [(2,400,RUST),(2,4096,VIOLET),(8,4096,TEAL)]:
        t=np.arange(fs*T)/fs
        y=np.cos(2*np.pi*8*t)+.8*np.cos(2*np.pi*8.7*t)
        f,a,_=fourier(y,fs,'hann',nfft)
        axes[1].plot(f,a,c=c,label=f'{T} с, NFFT={nfft}',marker='o' if nfft==400 else None,ms=3)
    axes[1].set(xlim=(6.8,10),title='Две компоненты 8,0 и 8,7 Гц')
    axes[1].legend(fontsize=8);decorate(axes[1],'Частота, Гц','мВ')
    return fig

def quality(records):
    fig,axes=plt.subplots(2,1,figsize=(9,4.6),layout='constrained')
    r=records['B'];fs=r['summary']['fs']
    f,t,s=sig.spectrogram(r['x'],fs=fs,nperseg=128,noverlap=112,window='hann',scaling='density')
    im=axes[0].pcolormesh(t,f,10*np.log10(np.maximum(s,1e-12)),cmap='magma',shading='auto',vmin=-72,vmax=-26)
    axes[0].set(ylim=(0,65),ylabel='Частота, Гц',title='Спектрограмма B · окно 128, перекрытие 112 отсчётов')
    fig.colorbar(im,ax=axes[0],label='дБ от 1 мВ²/Гц',pad=.01)
    for c,(k,r) in zip(COLORS,records.items()):
        axes[1].plot(*r['frame'].T,marker='o',c=c,ms=3,label=k)
    axes[1].legend(ncol=3);axes[1].set_title('Покадровое отношение мощностей в полосах')
    decorate(axes[1],'Время, с','дБ')
    return fig

def filters(r):
    fs=r['summary']['fs'];sos=bandpass(fs)
    fir=sig.firwin(201,CFG['filter_band_Hz'],pass_zero=False,fs=fs)
    f,h=sig.sosfreqz(sos,worN=2048,fs=fs)
    f2,h2=sig.freqz(fir,worN=2048,fs=fs)
    fig,axes=plt.subplots(1,2,figsize=(9,2.8),layout='constrained')
    axes[0].plot(f,40*np.log10(np.maximum(np.abs(h),1e-8)),c=TEAL,label='БИХ, два прохода')
    axes[0].plot(f2,20*np.log10(np.maximum(np.abs(h2),1e-8)),c=VIOLET,label='КИХ, 201 отсчёт')
    axes[0].set(xlim=(0,65),ylim=(-70,4),title='Частотная характеристика')
    decorate(axes[0],'Частота, Гц','Усиление, дБ');axes[0].legend(fontsize=8)
    axes[1].plot(r['t'][r['peaks'][1:]],1000*r['rr'],'.-',c=VIOLET,label='Измерение')
    axes[1].plot(r['t'][r['peaks'][1:]],1000*r['kalman'],'.-',c=TEAL,label='Фильтр Калмана')
    axes[1].set_title('Сглаживание RR на записи '+r['summary']['record']);axes[1].legend(fontsize=8)
    decorate(axes[1],'Время, с','Интервал, мс')
    return fig

def model():
    t,clean,noisy,y,ref,p,m=synthetic()
    fig,ax=plt.subplots(figsize=(9,2.2),layout='constrained')
    ax.plot(t,noisy,c='#a3acba',label='С помехами',lw=.7);ax.plot(t,clean,c=VIOLET,label='Известный эталон')
    ax.plot(t,y,c=TEAL,label='После фильтра');ax.set(xlim=(3,5.3));ax.legend(ncol=3,fontsize=8)
    decorate(ax,'Время, с','мВ')
    return fig
