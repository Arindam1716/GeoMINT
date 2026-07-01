import tensorflow as tf
from keras import layers, Model, Input


class SpatialGate(layers.Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.gap = layers.GlobalAveragePooling2D()
        self.fc1 = None
        self.fc2 = None

    def build(self, input_shape):
        C = input_shape[-1]
        bottleneck = max(C // 4, 4)
        self.fc1 = layers.Dense(bottleneck, activation='relu')
        self.fc2 = layers.Dense(C, activation='sigmoid')
        super().build(input_shape)

    def call(self, x):
        C = tf.shape(x)[-1]
        se = self.gap(x)
        se = self.fc1(se)
        se = self.fc2(se)
        se = tf.reshape(se, [-1, 1, 1, tf.shape(se)[-1]])
        return x * se

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        return super().get_config()


def build_geomint(patch_size=7, window=7,
                   n_heads=4, lstm_units=256):

    def branch_with_gate(inp, filters, name):
        x = layers.TimeDistributed(
            layers.Conv2D(filters[0], 3, padding='same', activation='relu'),
            name=f'{name}_c1'
        )(inp)
        x = layers.TimeDistributed(
            layers.LayerNormalization(), name=f'{name}_ln1'
        )(x)
        x = layers.TimeDistributed(
            layers.Conv2D(filters[1], 3, padding='same', activation='relu'),
            name=f'{name}_c2'
        )(x)
        x = layers.TimeDistributed(
            layers.Conv2D(filters[2], 3, padding='same', activation='relu'),
            name=f'{name}_c3'
        )(x)
        x = layers.TimeDistributed(
            layers.Dropout(0.3), name=f'{name}_drop'
        )(x)
        x = layers.TimeDistributed(
            SpatialGate(), name=f'{name}_sg'
        )(x)
        x = layers.TimeDistributed(
            layers.GlobalAveragePooling2D(), name=f'{name}_gap'
        )(x)
        return x

    def branch_no_gate(inp, filters, name):
        x = layers.TimeDistributed(
            layers.Conv2D(filters[0], 3, padding='same', activation='relu'),
            name=f'{name}_c1'
        )(inp)
        x = layers.TimeDistributed(
            layers.LayerNormalization(), name=f'{name}_ln1'
        )(x)
        x = layers.TimeDistributed(
            layers.Conv2D(filters[1], 3, padding='same', activation='relu'),
            name=f'{name}_c2'
        )(x)
        x = layers.TimeDistributed(
            layers.Conv2D(filters[2], 3, padding='same', activation='relu'),
            name=f'{name}_c3'
        )(x)
        x = layers.TimeDistributed(
            layers.Dropout(0.3), name=f'{name}_drop'
        )(x)
        x = layers.TimeDistributed(
            layers.GlobalAveragePooling2D(), name=f'{name}_gap'
        )(x)
        return x

    inp_i = Input(shape=(window, patch_size, patch_size, 1), name='insat')
    inp_s = Input(shape=(window, patch_size, patch_size, 4), name='sentinel')
    inp_e = Input(shape=(window, patch_size, patch_size, 4), name='era5')

    fi = branch_with_gate(inp_i, [32, 64, 64], 'insat')
    fs = branch_with_gate(inp_s, [64, 128, 64], 'sentinel')
    fe = branch_no_gate(inp_e, [64, 128, 64], 'era5')

    x = layers.Concatenate(axis=-1, name='fuse')([fi, fs, fe])

    x = layers.Bidirectional(
        layers.LSTM(lstm_units, return_sequences=True),
        name='bilstm'
    )(x)

    x_norm = layers.LayerNormalization(name='pre_mha_norm')(x)
    mha_out = layers.MultiHeadAttention(
        num_heads=n_heads,
        key_dim=(lstm_units * 2) // n_heads,
        value_dim=(lstm_units * 2) // n_heads,
        name='mha'
    )(query=x_norm, value=x_norm, key=x_norm)
    x = layers.Add(name='mha_residual')([x, mha_out])
    x = layers.LayerNormalization(name='post_mha_norm')(x)
    x = layers.Dropout(0.3, name='post_mha_drop')(x)

    x = layers.GlobalAveragePooling1D(name='temporal_pool')(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dense(64, activation='relu')(x)

    output = layers.Dense(2, name='output')(x)

    model = Model(
        inputs=[inp_i, inp_s, inp_e],
        outputs=output,
        name='GeoMINT'
    )
    return model
