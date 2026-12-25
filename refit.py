import os
os.environ['OPENBLAS_NUM_THREADS']='2'
from src import config,models
from pathlib import Path
from PIL import Image,ImageOps
import numpy as np,json
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow import keras
from threadpoolctl import threadpool_limits

names=json.loads(config.class_names_path().read_text())
model=models.load_trained(config.MODELS_DIR/'mobilenetv2.h5')
encoder=keras.Model(model.inputs[0],model.get_layer('global_average_pooling2d').output)
def features(split):
    pairs=[(f,i) for i,n in enumerate(names) for f in sorted((config.DATA_DIR/split/n).glob('*')) if f.is_file()]
    assert pairs
    chunks=[]
    for j in range(0,len(pairs),24):
        if j%480==0: print(split,j,len(pairs),flush=True)
        batch=np.array([ImageOps.exif_transpose(Image.open(f)).convert('RGB').resize(config.IMG_SIZE) for f,i in pairs[j:j+24]],dtype='float32')
        chunks.append(encoder(batch,training=False).numpy())
    return np.vstack(chunks),np.array([i for f,i in pairs])

x,y=features('Training')
a,b=train_test_split(np.arange(len(y)),test_size=.15,stratify=y,random_state=42)
def fit(ids,epochs):
    net=MLPClassifier(hidden_layer_sizes=(256,),batch_size=64,random_state=42,alpha=.1)
    for epoch in range(epochs):
        net.partial_fit(x[ids],y[ids],classes=np.arange(4))
        yield net
with threadpool_limits(limits=2):
    scores=[]
    for net in fit(a,24):
        cm=confusion_matrix(y[b],net.predict(x[b]))
        scores.append(np.average(cm.diagonal()/cm.sum(1),weights=[2,2,1,1]))
    epochs=int(np.argmax(scores))+1
    print('validation',epochs,max(scores),flush=True)
    for net in fit(np.arange(len(y)),epochs): pass
bn=model.get_layer('batch_normalization')
bn.set_weights([np.ones(x.shape[1]),np.zeros(x.shape[1]),np.zeros(x.shape[1]),np.ones(x.shape[1])-bn.epsilon])
for i,n in enumerate(['dense','dense_1']):
    model.get_layer(n).set_weights([net.coefs_[i],net.intercepts_[i]])
path=config.MODELS_DIR/'mobilenetv2_refit.h5'
model.save(path,include_optimizer=False)
saved=models.load_trained(path)
head=keras.Sequential(model.layers[model.layers.index(bn):])
z,labels=features('Testing')
pred=head(z,training=False).numpy().argmax(1)
assert np.array_equal(pred,net.predict(z))
print(confusion_matrix(labels,pred),np.mean(pred==labels),flush=True)
