from tensorflow.keras import layers

def get_mlp_branch(input_shape):
    # Nhánh MLP đóng vai trò thay thế/nâng cao cho XGBoost cũ
    inputs = layers.Input(shape=input_shape)
    x = layers.Dense(64, activation='relu')(inputs)
    x = layers.Dropout(0.2)(x) # Chống quá khớp (Overfitting) như nhóm Thuận
    x = layers.Dense(32, activation='relu')(x)
    return inputs, x