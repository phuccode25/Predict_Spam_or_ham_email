import re
import string
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from email_obj import Email

class Preprocessor:
    def __init__(self, file_path):
        self.file_path = file_path
        self.vectorizer = TfidfVectorizer()

    def load_data(self):
        # Đọc file
        df = pd.read_csv(self.file_path, encoding="latin-1")

        # Nếu có cột v1, v2 (dataset spam nổi tiếng)
        if "v1" in df.columns and "v2" in df.columns:
            df = df[["v1", "v2"]]
            df.columns = ["label", "text"]
        else:
            # Lấy 2 cột đầu
            df = df.iloc[:, :2]
            df.columns = ["label", "text"]

        # Bỏ dòng trống hoặc nan
        df = df.dropna(subset=["label", "text"])

        # Loại nhãn "nan" dạng chuỗi
        df = df[df["label"].astype(str).str.lower() != "nan"]

        # Reset lại index
        df = df.reset_index(drop=True)

        # Chuyển sang danh sách Email
        emails = [Email(row["label"], row["text"]) for _, row in df.iterrows()]

        return emails  # QUAN TRỌNG: phải return

    def clean_text(self, text):
        if not isinstance(text, str):
            text = str(text) if text is not None else ""
        text = text.lower()
        text = re.sub(r"http\S+|www\S+|https\S+", '', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = re.sub(r'\d+', '', text)
        return text.strip()

    def prepare_features(self, emails):
        texts = [self.clean_text(e.text) for e in emails if e.text]
        labels = [e.label for e in emails if e.text]
        X = self.vectorizer.fit_transform(texts)
        return X, labels

    def transform_new(self, text):
        clean = self.clean_text(text)
        return self.vectorizer.transform([clean])
