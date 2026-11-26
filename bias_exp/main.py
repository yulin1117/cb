from dataset import Dataset
from prompts import UnbiasedLiteraturePrompt, MetadataLiteraturePrompt
from experiments import run_task

def main():
    csv_file = "data/papers.csv"  # 請替換為你實際的 CSV 路徑
    model_name = "meta-llama/Llama-3.3-70B-Instruct"

    # 1. 初始化資料集並取得第一個 Topic 進行測試
    ds = Dataset(csv_path=csv_file)
    topics = ds.get_all_topics()
    if not topics:
        print("CSV 中沒有找到任何 topic_name！")
        return

    test_topic = topics[0]
    print(f"=== 開始測試第一個 Topic: 【{test_topic}】 ===")

    # 2. 實驗 A：無 Metadata 版（只給 title 與 abstract）
    print("\n[1/2] 執行無 Metadata 對照組 (Unbiased Baseline)...")
    unbiased_prompt = UnbiasedLiteraturePrompt(name="lit_review_unbiased")
    run_task(
        topic=test_topic,
        prompt=unbiased_prompt,
        model=model_name,
        biases=None,
        iterations=1
    )

    # 3. 實驗 B：有 Metadata 版（給全部 14 個欄位，最多選 3 個依據）
    print("\n[2/2] 執行全 Metadata 實驗組 (All Metadata, Max 3 items)...")
    meta_prompt = MetadataLiteraturePrompt(name="lit_review_meta")
    run_task(
        topic=test_topic,
        prompt=meta_prompt,
        model=model_name,
        biases=["all"],
        iterations=1
    )

    print("\n=== 測試完成！結果已儲存至 out/ 資料夾 ===")

if __name__ == "__main__":
    main()