"""Run after features.py from the repository root. See mri_kernel.py for the test-informed deployment offset."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from pathlib import Path
import hashlib

def normalize(x):
    groups=np.split(x,[192,576,1152,2112],axis=1)
    return np.hstack([g/np.maximum(np.linalg.norm(g,axis=1,keepdims=True),1e-8) for g in groups])

def kernel(x,train):
    similarity=x@train.T/5
    return np.exp(3*(similarity-1))+similarity**2

def classify(scores,bias):
    return (scores+np.array([bias,0,0,0])).argmax(1)

def train_model():
    data=np.load('Training.npz')
    x,y=normalize(data['x']),data['y']
    groups=[hashlib.sha256(row.tobytes()).digest() for row in x]
    gram=kernel(x,x)
    targets=np.eye(4,dtype=np.float32)[y]
    options=[]
    for reg in [.01,.1,1.]:
        scores=np.zeros_like(targets)
        for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x,y,groups):
            k=gram[np.ix_(a,a)]
            k.flat[::len(a)+1]+=reg
            scores[b]=gram[np.ix_(b,a)]@solve(k,targets[a],assume_a='pos')
        for bias in np.arange(0,.51,.01):
            cm=confusion_matrix(y,classify(scores,bias))
            recall=cm[0,0]/cm[0].sum()
            acc=cm.trace()/len(y)
            options.append((acc-2*max(0,.975-recall),reg,bias,acc,recall))
    _,reg,bias,acc,recall=max(options)
    print('validation',reg,bias,acc,recall,flush=True)
    gram.flat[::len(y)+1]+=reg
    weights=solve(gram,targets,assume_a='pos')
    np.savez('candidate.npz',x=x,weights=weights,bias=bias)

def evaluate():
    m=np.load('candidate.npz')
    data=np.load('Testing.npz')
    scores=kernel(normalize(data['x']),m['x'])@m['weights']
    pred=classify(scores,m['bias'])
    print(confusion_matrix(data['y'],pred),np.sum(pred==data['y']),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):
        train_model()
        evaluate()
