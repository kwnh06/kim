from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


class URLProcessor:
    def __init__(self, max_len=200):
        self.max_len = max_len
        # Tokenizer cấp độ ký tự để học cấu trúc link lừa đảo
        self.tokenizer = Tokenizer(char_level=True, lower=True)

    def fit(self, url_list):
        self.tokenizer.fit_on_texts(url_list)

    def transform(self, url_list):
        # Chuyển văn bản thành dãy số (Sequences)
        sequences = self.tokenizer.texts_to_sequences(url_list)
        # Cắt hoặc thêm 0 để đạt độ dài cố định (Padding)
        return pad_sequences(sequences, maxlen=self.max_len)

    def get_vocab_size(self):
        return len(self.tokenizer.word_index) + 1