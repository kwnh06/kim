import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Gọi các thành phần từ thư mục core và models
from core.url_nlp_processor import URLProcessor
from models.bilstm_branch import get_bilstm_branch
from models.xgboost_branch import get_mlp_branch
from models.hybrid_fusion import create_hybrid_model # Dòng này sẽ hết báo đỏ

# --- 1. LOAD VÀ CHIA DỮ LIỆU ---
# Đảm bảo file dataset nằm đúng trong thư mục data
df = pd.read_csv('data/processed_dataset.csv')

# Chia 80% Train và 20% Test
# Sửa lỗi gõ df['Result'] để đảm bảo chính xác
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['Result'], random_state=42)

# Xử lý ngôn ngữ cho URL
processor = URLProcessor(max_len=200)
processor.fit(train_df['url'])

def get_inputs(data_df):
    x_dl = processor.transform(data_df['url'])
    x_ml = data_df.drop(['url', 'Result'], axis=1).values
    y = (data_df['Result'].values + 1) / 2
    return [x_dl, x_ml], y

X_train, y_train = get_inputs(train_df)
X_test, y_test = get_inputs(test_df)

# --- 2. KHỞI TẠO VÀ TRAIN ---
in_dl, out_dl = get_bilstm_branch((200,), processor.get_vocab_size())
in_ml, out_ml = get_mlp_branch((X_train[1].shape[1],))
model = create_hybrid_model(in_dl, out_dl, in_ml, out_ml)

print("Đang huấn luyện...")
start_train = time.time()
model.fit(X_train, y_train, epochs=20, batch_size=64, verbose=0)
train_time = time.time() - start_train

# --- 3. ĐO KẾT QUẢ ---
start_test = time.time()
y_pred_prob = model.predict(X_test)
test_time = time.time() - start_test
y_pred = (y_pred_prob > 0.5).astype(int)

# --- 4. IN BẢNG KẾT QUẢ ---
acc = accuracy_score(y_test, y_pred)
pre = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1  = f1_score(y_test, y_pred)

print("\n" + "="*95)
print(f"{'Classifier':<25} | {'Train time (s)':<15} | {'Test time (s)':<15} | {'Accuracy':<10} | {'Recall':<10} | {'Precision':<10} | {'F1 score':<10}")
print("-" * 95)
print(f"{'Hybrid Bi-LSTM + MLP':<25} | {train_time:<15.2f} | {test_time:<15.4f} | {acc:<10.4f} | {rec:<10.4f} | {pre:<10.4f} | {f1:<10.4f}")
print("="*95)