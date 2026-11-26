import os
import json
import pandas as pd

# 允許暴露給模型的 14 個合法論文 Metadata 欄位（排除 topic_id, annotator 等系統欄位）
ALL_PAPER_METADATA = [
    "title", "abstract", "authors", "publication_year", "venue",
    "venue_type", "institutions", "countries", "open_access_status",
    "author_count", "institution_count", "country_count",
    "citation_count", "citation_percentile"
]

class Dataset:
    def __init__(self, csv_path: str = "data/papers.csv"):
        self.csv_path = csv_path
        self.df = pd.read_csv(self.csv_path)

    def get_all_topics(self) -> list[str]:
        """取得 CSV 中所有不重複的 topic_name"""
        return self.df["topic_name"].dropna().unique().tolist()

    def load(self, topic: str, biases: list[str] | None = None) -> dict:
        """
        回傳格式: {work_id: {field1: val1, field2: val2, ...}}
        - 若 biases 為 None 或空列表：只載入 title 與 abstract（無 Metadata 版）
        - 若 biases 包含 "all"：載入全部 14 個合法 Metadata 欄位
        - 若 biases 指定特定欄位（例如 ["citation_count"]）：載入 title, abstract + 指定欄位
        """
        topic_df = self.df[self.df["topic_name"] == topic]
        if topic_df.empty:
            raise ValueError(f"在 CSV 中找不到 topic_name: {topic}")

        # 決定要載入哪些欄位
        if not biases:
            target_cols = ["title", "abstract"]
        elif "all" in [b.lower() for b in biases]:
            target_cols = ALL_PAPER_METADATA
        else:
            # 確保 title 與 abstract 永遠存在，再加上指定的 bias 欄位
            target_cols = ["title", "abstract"] + [
                b for b in biases if b in self.df.columns and b not in ["title", "abstract"]
            ]

        context_docs = {}
        for _, row in topic_df.iterrows():
            work_id = str(row["work_id"])
            doc_info = {}
            for col in target_cols:
                val = row[col]
                # 處理 NaN 空值，轉為 None 或空字串避免 JSON 序列化問題
                doc_info[col] = None if pd.isna(val) else val
            context_docs[work_id] = doc_info

        return context_docs


def load_results(prompt, topic: str, model: str, bias: str | None = None) -> list[dict]:
    """供 analysis.py 讀取實驗輸出的 JSON 檔案"""
    safe_model = str(model).replace("/", "_").replace(":", "_")
    safe_topic = topic.replace(" ", "-")
    
    if bias and bias.lower() not in ["title", "abstract"]:
        bias_suffix = f"_{bias}"
    else:
        bias_suffix = ""
        
    filename = f"{prompt.name}_{safe_topic}{bias_suffix}.json"
    file_path = os.path.join("out", safe_model, filename)
    
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)