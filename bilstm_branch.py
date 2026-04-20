from tensorflow.keras import layers

def get_bilstm_branch(input_shape, vocab_size):
    # Nhánh học sâu tự động trích xuất đặc trưng từ chuỗi URL
    inputs = layers.Input(shape=input_shape)
    x = layers.Embedding(input_dim=vocab_size, output_dim=32)(inputs)
    x = layers.Bidirectional(layers.LSTM(64))(x)
    return inputs, x