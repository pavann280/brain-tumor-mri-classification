"""Model definitions: a custom CNN and transfer-learning wrappers.

Every model takes raw RGB pixels in 0-255 and does its own input scaling as the
first layers, so a saved .h5 can be fed an ordinary resized image.
"""
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import (
    EfficientNetB0,
    InceptionV3,
    MobileNetV2,
    ResNet50,
)

from . import config


@keras.utils.register_keras_serializable(package="btmri")
class ResNetPreprocess(layers.Layer):
    """Caffe-style ResNet50 preprocessing (RGB->BGR, subtract ImageNet mean).

    A proper layer (not a Lambda) so the .h5 file reloads without unsafe deserialization.
    """

    MEAN_BGR = np.array([103.939, 116.779, 123.68], dtype="float32")

    def call(self, x):
        x = x[..., ::-1]
        return x - self.MEAN_BGR


def _scale_neg1_1():
    return layers.Rescaling(1.0 / 127.5, offset=-1.0)


# name -> (constructor, factory for the matching input-preprocessing layer)
TRANSFER_REGISTRY = {
    "resnet50": (ResNet50, ResNetPreprocess),
    "mobilenetv2": (MobileNetV2, _scale_neg1_1),
    "inceptionv3": (InceptionV3, _scale_neg1_1),
    "efficientnetb0": (EfficientNetB0, lambda: layers.Identity()),  # rescales internally
}


def build_custom_cnn(input_shape=config.INPUT_SHAPE, num_classes=4) -> keras.Model:
    """4 conv blocks (double conv + BN + ReLU + pool + dropout) -> GAP -> dense head."""
    inputs = keras.Input(shape=input_shape)
    x = layers.Rescaling(1.0 / 255)(inputs)                    # normalise to 0-1

    for filters in (32, 64, 128, 256):
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=config.CUSTOM_MODEL)


def build_transfer_model(
    name, input_shape=config.INPUT_SHAPE, num_classes=4, pretrained=True
) -> keras.Model:
    """Pretrained backbone (frozen) + new classification head."""
    ctor, make_pre = TRANSFER_REGISTRY[name]
    base = ctor(
        include_top=False,
        weights="imagenet" if pretrained else None,
        input_shape=input_shape,
    )
    base.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = make_pre()(inputs)
    x = base(x, training=False)                                # keep BN in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=name)


def build_model(name, num_classes, pretrained=True) -> keras.Model:
    if name == config.CUSTOM_MODEL:
        return build_custom_cnn(num_classes=num_classes)
    if name in TRANSFER_REGISTRY:
        return build_transfer_model(name, num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown model '{name}'. Choose from {config.ALL_MODELS}")


def unfreeze_top_layers(model: keras.Model, n_layers=config.FINE_TUNE_LAYERS) -> None:
    """Fine-tuning: make the last `n_layers` of the backbone trainable (BN stays frozen)."""
    base = next(l for l in model.layers if isinstance(l, keras.Model))
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def load_trained(path) -> keras.Model:
    """Load a saved .h5 model (custom layers are registered by importing this module)."""
    return keras.models.load_model(path, compile=False)
