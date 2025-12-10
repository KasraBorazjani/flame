import tensorflow as tf
from tensorflow import keras
from keras import layers, Model

# ---------- building blocks ----------
def ConvBlock(x, filters, k=3, s=1):
    x_in = x
    x = layers.Conv2D(filters, k, strides=s, padding='same', use_bias=False)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.Activation('relu')(x)
    # light residual when shape matches
    if x_in.shape[-1] == filters and s == 1:
        x = layers.Add()([x, x_in])
    return x

def ModalityEncoder(name_prefix, d_model=256, depth=3, stem_filters=32):
    """Returns a function that applies the same encoder to a single-modality input (H,W,1)."""
    def apply(x):
        x = ConvBlock(x, stem_filters, k=3, s=1)
        for i in range(depth-1):
            x = ConvBlock(x, stem_filters * (2 if i == 0 else 1), k=3, s=2 if i == 0 else 1)
            x = ConvBlock(x, stem_filters * (2 if i == 0 else 1), k=3, s=1)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(d_model)(x)                     # project to token
        x = layers.LayerNormalization(epsilon=1e-6)(x)
        return x
    return apply

class TransformerBlock(layers.Layer):
    def __init__(self, d_model=256, n_heads=4, mlp_ratio=4, drop=0.0, **kwargs):
        super().__init__(**kwargs)
        self.ln1 = layers.LayerNormalization(epsilon=1e-6)
        self.mha = layers.MultiHeadAttention(num_heads=n_heads, key_dim=d_model, dropout=drop)
        self.ln2 = layers.LayerNormalization(epsilon=1e-6)
        self.mlp = tf.keras.Sequential([
            layers.Dense(d_model * mlp_ratio, activation='relu'),
            layers.Dropout(drop),
            layers.Dense(d_model),
            layers.Dropout(drop),
        ])
    def call(self, x, training=None):
        # x: [B, M, d]
        h = self.ln1(x)
        h = self.mha(h, h, training=training)
        x = x + h
        h = self.ln2(x)
        h = self.mlp(h, training=training)
        return x + h

# optional: a small trainable CLS token to aggregate tokens
class CLSToken(layers.Layer):
    def __init__(self, d_model=256):
        super().__init__()
        self.cls = None
        self.d_model = d_model
    def build(self, input_shape):
        self.cls = self.add_weight('cls_token', shape=(1, 1, self.d_model),
                                   initializer='zeros', trainable=True)
    def call(self, x):
        # x: [B, M, d]
        B = tf.shape(x)[0]
        cls = tf.tile(self.cls, [B, 1, 1])
        return tf.concat([cls, x], axis=1)  # [B, 1+M, d]

# ---------- the model you can call from your training code ----------
def build_model(input_shape=(256, 2, 3),               # (H, W, num_modalities)
                num_outputs=10,
                activation_function='softmax',
                d_model=256,
                encoder_depth=2,
                fusion='concat',                  # 'concat' or 'transformer'
                n_transformer_layers=2,
                n_heads=4,
                modality_dropout_rate=0.0):
    """
    Returns a tf.keras.Model compatible with your code.
    - input_shape must have channels_last with channels = num_modalities
    - fusion: 'concat' (concat tokens + MLP) or 'transformer' (self-attn over tokens with CLS)
    """

    H, W, M = input_shape
    inp = layers.Input(shape=input_shape)

    # Split modalities -> list of tensors (H, W, 1)
    # (Assumes each modality sits in its own channel)
    modalities = []
    for m in range(M):
        modalities.append(layers.Lambda(lambda z, m=m: z[..., m:m+1])(inp))

    # (Optional) Modality dropout: randomly drop entire modality channels during training
    if modality_dropout_rate > 0.0:
        modalities = [layers.Dropout(modality_dropout_rate)(x) for x in modalities]

    # Tie encoders or allow per-modality encoders?
    # Here we share the same encoder weights across modalities to control params.
    # encoder = ModalityEncoder('enc', d_model=d_model, depth=encoder_depth, stem_filters=32)
    encoders = [ModalityEncoder(f'enc_{m}', d_model=d_model, depth=encoder_depth, stem_filters=32) for m in range(M)]
    tokens = [encoder(x) for encoder, x in zip(encoders, modalities)]          # list of [B, d_model]
    T = layers.Stack()(tokens) if hasattr(layers, 'Stack') else layers.Lambda(lambda xs: tf.stack(xs, axis=1))(tokens)  # [B, M, d]

    # Add learned per-modality embeddings (optional)
    # mod_emb = tf.Variable(tf.random.normal([1, M, d_model]), name='modality_embed')
    # T = layers.Lambda(lambda t: t + mod_emb)(T)

    # --- Fusion ---
    if fusion == 'concat':
        f = layers.Flatten()(T)                        # [B, M*d]
        f = layers.Dense(d_model, activation='relu')(f)
        f = layers.LayerNormalization(epsilon=1e-6)(f)
        fused = f
    elif fusion == 'transformer':
        x = CLSToken(d_model=d_model)(T)              # [B, 1+M, d]
        for _ in range(n_transformer_layers):
            x = TransformerBlock(d_model=d_model, n_heads=n_heads)(x)
        # take CLS
        fused = layers.Lambda(lambda z: z[:, 0])(x)   # [B, d]
        fused = layers.LayerNormalization(epsilon=1e-6)(fused)
    else:
        raise ValueError("fusion must be 'concat' or 'transformer'")

    # --- Head(s) ---
    head = layers.Dense(d_model//2, activation='relu')(fused)
    head = layers.Dropout(0.2)(head)
    out = layers.Dense(num_outputs, activation=activation_function)(head)

    return Model(inp, out)


# ---------- the model you can call from your training code ----------
def build_model_ed(input_shape=(256, 2, 3),               # (H, W, num_modalities)
                num_outputs=10,
                activation_function='softmax',
                d_model=256,
                encoder_depth=2,
                modality_dropout_rate=0.0,
                **kwargs):
    """
    Returns a tf.keras.Model compatible with your code.
    - input_shape must have channels_last with channels = num_modalities
    - fusion: 'concat' (concat tokens + MLP) or 'transformer' (self-attn over tokens with CLS)
    """
    encoder_depth = kwargs.get('encoder_depth', 2)

    H, W, M = input_shape
    inp = layers.Input(shape=input_shape)

    # Split modalities -> list of tensors (H, W, 1)
    # (Assumes each modality sits in its own channel)
    modalities = []
    for m in range(M):
        modalities.append(layers.Lambda(lambda z, m=m: z[..., m:m+1])(inp))

    # (Optional) Modality dropout: randomly drop entire modality channels during training
    if modality_dropout_rate > 0.0:
        modalities = [layers.Dropout(modality_dropout_rate)(x) for x in modalities]

    # Tie encoders or allow per-modality encoders?
    # Here we share the same encoder weights across modalities to control params.
    # encoder = ModalityEncoder('enc', d_model=d_model, depth=encoder_depth, stem_filters=32)
    encoders = [ModalityEncoder(f'enc_{m}', d_model=d_model, depth=encoder_depth, stem_filters=32) for m in range(M)]
    tokens = [encoder(x) for encoder, x in zip(encoders, modalities)]          # list of [B, d_model]
    T = layers.Stack()(tokens) if hasattr(layers, 'Stack') else layers.Lambda(lambda xs: tf.stack(xs, axis=1))(tokens)  # [B, M, d]

    # Add learned per-modality embeddings (optional)
    # mod_emb = tf.Variable(tf.random.normal([1, M, d_model]), name='modality_embed')
    # T = layers.Lambda(lambda t: t + mod_emb)(T)

    # --- Fusion ---
    f = layers.Flatten()(T)                        # [B, M*d]
    f = layers.Dense(d_model, activation='relu')(f)
    f = layers.LayerNormalization(epsilon=1e-6)(f)
    fused = f

    # --- Head(s) ---
    head = layers.Dense(d_model//2, activation='relu')(fused)
    head = layers.Dropout(0.2)(head)
    out = layers.Dense(num_outputs, activation=activation_function)(head)

    return Model(inp, out)
