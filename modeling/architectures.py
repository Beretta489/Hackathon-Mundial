import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def resnet_block(x, filters, kernel_size, stride=1):
    shortcut = x
    x = layers.Conv1D(filters, kernel_size, strides=stride, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(filters, kernel_size, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    if stride > 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, strides=stride, padding='same')(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.add([x, shortcut])
    x = layers.ReLU()(x)
    return x

def build_advanced_model(local_view_shape, global_view_shape, num_classes=2):
    local_input = layers.Input(shape=local_view_shape, name='local_input')
    x_local = resnet_block(local_input, 32, 7)
    x_local = layers.MaxPool1D(2)(x_local)
    x_local = resnet_block(x_local, 64, 5)
    x_local = layers.GlobalAveragePooling1D()(x_local)

    global_input = layers.Input(shape=global_view_shape, name='global_input')
    x_global = resnet_block(global_input, 32, 11)
    x_global = layers.MaxPool1D(2)(x_global)
    x_global = resnet_block(x_global, 64, 9)
    x_global = layers.GlobalAveragePooling1D()(x_global)

    concatenated = layers.concatenate([x_local, x_global])
    x = layers.Dense(256, activation='relu')(concatenated)
    x = layers.Dropout(0.5)(x)
    output = layers.Dense(num_classes, activation='softmax', name='output')(x)

    model = keras.Model(inputs=[local_input, global_input], outputs=output)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model
