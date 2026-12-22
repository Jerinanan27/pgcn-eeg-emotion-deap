"""
rev_features.py
===============
Feature and functional-graph code copied verbatim from preprocessing/preprocess_fusion.py
(the code that produced the released datasets), used to build the 60-s EEG features.
build_struct lives in rev_data.py because the revision also tests a symmetric region set.
"""
import numpy as np
import torch
from scipy import signal

FS=128; N_CH=32; BASELINE=3*FS; TRIAL_USE=33*FS
WIN_SAMP=4*FS; STEP_SAMP=1*FS; N_WIN=29

BANDS={"theta":(4,8),"alpha":(8,13),"beta":(13,30),
       "gamma":(30,45),"hgamma":(45,60)}
BAND_LIST=["theta","alpha","beta","gamma","hgamma"]
EDGE_TOPK=12

SYM_PAIRS=[(0,16),(1,17),(2,19),(3,20),(4,21),(5,22),
           (6,24),(7,25),(8,26),(9,27),(10,28),(11,29),(12,30),(13,31)]
BRAIN_REGIONS=[
    [0,1,2,3],[16,17,19,20],[18,4,5,21,22],
    [6,7,8,9],[23,24,25,26,27],[10,11,12,15],[13,14,28,29,30,31],
]

def bandpass(x,lo,hi,fs=FS,order=4):
    nyq=fs/2.; hi=min(hi,nyq-.5); lo=min(lo,nyq-1.)
    if lo>=hi: return np.zeros_like(x)
    b,a=signal.butter(order,[lo/nyq,hi/nyq],btype="band")
    return signal.filtfilt(b,a,x,axis=-1)

def de(x): return .5*np.log(2*np.pi*np.e*(np.var(x,axis=-1)+1e-8))
def log_var(x): return np.log(np.var(x,axis=-1)+1e-8)
def log_en(x): return np.log(np.sum(x**2,axis=-1)+1e-8)

def hjorth(x):
    act=np.var(x,axis=-1); d1=np.diff(x,axis=-1)
    mob=np.sqrt(np.var(d1,axis=-1)/(act+1e-8)); d2=np.diff(d1,axis=-1)
    cmp=np.sqrt(np.var(d2,axis=-1)/(np.var(d1,axis=-1)+1e-8))/(mob+1e-8)
    return np.log(act+1e-8),mob,cmp

def spec_ent(x,fs=FS):
    _,p=signal.welch(x,fs=fs,nperseg=128)
    p=p/(p.sum(axis=-1,keepdims=True)+1e-8)
    return -np.sum(p*np.log(p+1e-8),axis=-1)

def extract_features(win):
    C=win.shape[0]; F=np.zeros((C,21),dtype=np.float32)
    for b,band in enumerate(BAND_LIST):
        lo,hi=BANDS[band]; filt=bandpass(win,lo,hi)
        F[:,b]=de(filt); F[:,5+b]=log_var(filt)
    a,m,c=hjorth(win)
    F[:,10]=a; F[:,11]=m; F[:,12]=c
    F[:,13]=spec_ent(win); F[:,14]=log_en(win); F[:,15]=0.
    pm={}
    for l,r in SYM_PAIRS: pm[l]=(r,True); pm[r]=(l,False)
    for ch in range(C):
        if ch in pm:
            pt,il=pm[ch]
            F[ch,16:21]=(F[ch,:5]-F[pt,:5]) if il else (F[pt,:5]-F[ch,:5])
    return np.clip(F,-20,20)

def build_func(win,topk=EDGE_TOPK):
    z=(win-win.mean(axis=1,keepdims=True))/(win.std(axis=1,keepdims=True)+1e-8)
    conn=np.abs((z@z.T)/win.shape[1]).astype(np.float32)
    np.fill_diagonal(conn,0)
    rows,cols,wts=[],[],[]
    for i in range(conn.shape[0]):
        idx=np.argsort(conn[i])[::-1][:topk]
        for j in idx:
            if conn[i,j]>0: rows.append(i);cols.append(j);wts.append(float(conn[i,j]))
    if not rows:
        return torch.empty((2,0),dtype=torch.long),torch.empty((0,),dtype=torch.float32)
    return (torch.tensor([rows,cols],dtype=torch.long),
            torch.tensor(wts,dtype=torch.float32))

def make_labels(lbl):
    v=int(lbl[0]>5);a=int(lbl[1]>5);d=int(lbl[2]>5);l=int(lbl[3]>5)
    return torch.tensor([v,a,d,l,v*2+a],dtype=torch.long)

