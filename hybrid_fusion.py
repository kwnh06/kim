from tensorflow.keras import layers, Model


def create_hybrid_model(dl_in, dl_out, ml_in, ml_out):
    # Lớp hợp nhất (Concatenate)
    merged = layers.Concatenate()([dl_out, ml_out])

    # Các lớp quyết định cuối cùng
    z = layers.Dense(64, activation='relu')(merged)
    z = layers.Dense(32, activation='relu')(z)
    output = layers.Dense(1, activation='sigmoid')(z)

    model = Model(inputs=[dl_in, ml_in], outputs=output)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model