from preprocessor import Preprocessor
from classifier import SpamClassifier
from evaluator import Evaluator
from sklearn.model_selection import train_test_split
import pandas as pd

if __name__ == "__main__":
    # 1. Load & preprocess
    prep = Preprocessor("spam.csv")
    emails = prep.load_data()

    # Kiểm tra dữ liệu
    if not emails:
        raise ValueError("Không tải được dữ liệu từ file spam.csv")

    labels_list = [e.label for e in emails]
    print("Số mẫu:", len(emails))
    print("Thống kê nhãn:")
    print(pd.Series(labels_list).value_counts())

    # 2. Chuẩn bị features
    X, y = prep.prepare_features(emails)

    # 3. Chia dữ liệu
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Train
    clf = SpamClassifier()
    clf.train(X_train, y_train)

    # 5. Dự đoán & đánh giá
    y_pred = clf.predict(X_test)
    Evaluator.evaluate(y_test, y_pred)

    # 6. Dự đoán thử
    sample = "Congratulations! You have won $1000 cash. Click here to claim."
    sample_vec = prep.transform_new(sample)
    print("Sample prediction:", clf.predict_one(sample_vec))
