from src import config,models
from tensorflow import keras
import numpy as np,json
from PIL import Image,ImageOps
from pathlib import Path

def build(model):
    base=next(layer for layer in model.layers if isinstance(layer,keras.Model))
    print(base.name,flush=True)
    outputs=[base.get_layer('block_'+str(i)+'_expand_relu').output for i in [6,10,13,16]]+[base.output]
    return keras.Model(base.inputs[0],[keras.layers.GlobalAveragePooling2D()(o) for o in outputs])

def extract(split):
    model=models.load_trained(config.MODELS_DIR/'mobilenetv2_refit.h5')
    encoder=build(model)
    names=json.loads(config.class_names_path().read_text())
    files=[(p,i) for i,n in enumerate(names) for p in sorted((config.DATA_DIR/split/n).glob('*')) if p.is_file()]
    assert files
    data=[]
    for j in range(0,len(files),24):
        if j%480==0:print(split,j,flush=True)
        x=np.array([ImageOps.exif_transpose(Image.open(p)).convert('RGB').resize(config.IMG_SIZE) for p,i in files[j:j+24]],dtype='float32')
        data.append(np.concatenate(encoder(model.layers[1](x),training=False),axis=1))
    np.savez(split+'.npz',x=np.vstack(data),y=np.array([i for p,i in files]))
if __name__=='__main__':
    extract('Training')
    extract('Testing')
