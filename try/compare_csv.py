from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

#/home/yuzh952h/workspaces/horse/yuzh952h-cb/out/openalex/papers.csv
#python try/compare_csv.py /home/yuzh952h/workspaces/horse/yuzh952h-cb/out/openalex/papers.csv /home/yuzh952h/workspaces/horse/yuzh952h-cb/out/openalex/papers2.csv --key None --out /home/yuzh952h/workspaces/horse/yuzh952h-cb/out/openalex/papersdiff.csv
def compare_csv(
    file1: str | Path,
    file2: str | Path,
    key_col: str | None = "id",
    output_diff: str | Path | None = None,
):
    """比對兩個 CSV 檔案的形狀、欄位、增刪列及內容差異。

    :param file1: 基準 CSV 檔案路徑 (Old / Base)
    :param file2: 目標 CSV 檔案路徑 (New / Target)
    :param key_col: 用於對齊的主鍵欄位名稱 (若無則填 None 進行按 index 比對)
    :param output_diff: 若有差異，匯出差異明細 CSV 的路徑
    """
    file1, file2 = Path(file1), Path(file2)
    print(f"🔍 正在比對:\n  [File 1]: {file1}\n  [File 2]: {file2}\n")

    # 讀取為字串格式以避免型別轉換（如 float / int）造成虛假差異
    df1 = pd.read_csv(file1, dtype=str).fillna("")
    df2 = pd.read_csv(file2, dtype=str).fillna("")

    is_identical = True

    # -------------------------------------------------------------
    # 1. 檢查形狀與欄位 (Columns & Shape)
    # -------------------------------------------------------------
    print("=" * 50)
    print("1. 基本結構比對 (Shape & Columns)")
    print("=" * 50)
    print(f"File 1 尺寸: {df1.shape[0]} 列, {df1.shape[1]} 欄")
    print(f"File 2 尺寸: {df2.shape[0]} 列, {df2.shape[1]} 欄")

    cols1, cols2 = list(df1.columns), list(df2.columns)
    if cols1 != cols2:
        is_identical = False
        print("❌ 欄位不一致！")
        only_in_1 = set(cols1) - set(cols2)
        only_in_2 = set(cols2) - set(cols1)
        if only_in_1:
            print(f"  - 僅存在於 File 1 的欄位: {only_in_1}")
        if only_in_2:
            print(f"  - 僅存在於 File 2 的欄位: {only_in_2}")
    else:
        print("✅ 欄位名稱與順序完全一致。")

    # -------------------------------------------------------------
    # 2. 檢查資料列差異 (Rows added / removed / modified)
    # -------------------------------------------------------------
    print("\n" + "=" * 50)
    print(f"2. 資料內容比對 (基準主鍵: {key_col if key_col else 'Row Index'})")
    print("=" * 50)

    # 快速 hash / 完全一致性檢查
    if df1.equals(df2):
        print("🎉 恭喜！兩個 CSV 檔案完全一致（0 差異）。")
        return True

    is_identical = False

    if key_col and key_col in df1.columns and key_col in df2.columns:
        # 依據主鍵比對
        set1 = set(df1[key_col])
        set2 = set(df2[key_col])

        removed_keys = set1 - set2
        added_keys = set2 - set1
        common_keys = set1 & set2

        print(f"共有資料列數: {len(common_keys)}")
        if removed_keys:
            print(f"❌ 僅存在於 File 1 (已刪除): {len(removed_keys)} 筆")
            print(f"   範例: {list(removed_keys)[:5]}")
        if added_keys:
            print(f"❌ 僅存在於 File 2 (新增): {len(added_keys)} 筆")
            print(f"   範例: {list(added_keys)[:5]}")

        # 比對共有 key 的欄位數值差異
        df1_indexed = df1.set_index(key_col)
        df2_indexed = df2.set_index(key_col)
        common_cols = [c for c in cols1 if c in cols2 and c != key_col]

        diff_records = []
        for k in common_keys:
            r1 = df1_indexed.loc[k]
            r2 = df2_indexed.loc[k]

            # 處理重複 key 的情況
            if isinstance(r1, pd.DataFrame):
                r1 = r1.iloc[0]
            if isinstance(r2, pd.DataFrame):
                r2 = r2.iloc[0]

            for col in common_cols:
                val1 = str(r1[col])
                val2 = str(r2[col])
                if val1 != val2:
                    diff_records.append(
                        {
                            key_col: k,
                            "Column": col,
                            "File1_Value": val1,
                            "File2_Value": val2,
                        }
                    )

        if diff_records:
            print(f"\n❌ 共有資料中，發現 {len(diff_records)} 處欄位數值不符！")
            diff_df = pd.DataFrame(diff_records)
            print("\n前 10 筆差異明細:")
            print(diff_df.head(10).to_string(index=False))

            if output_diff:
                diff_df.to_csv(output_diff, index=False, encoding="utf-8")
                print(f"\n💾 完整差異清單已存至: {output_diff}")
        else:
            print("✅ 共有資料列的內容完全相符。")

    else:
        # 無主鍵時，使用 pandas compare 按行列比對
        print("未指定主鍵或主鍵不存在，使用純行列位置比對...")
        if df1.shape == df2.shape and cols1 == cols2:
            diff_df = df1.compare(df2, result_names=("File1", "File2"))
            print(f"❌ 發現共 {len(diff_df)} 列存在差異：")
            print(diff_df.head(10))
            if output_diff:
                diff_df.to_csv(output_diff, encoding="utf-8")
                print(f"\n💾 差異明細已儲存至: {output_diff}")
        else:
            print("❌ 檔案維度不同，無法進行純矩陣位置 compare。")

    return is_identical


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="比較兩個 CSV 檔案的差異")
    parser.add_argument("file1", help="第一個 CSV 檔案路徑")
    parser.add_argument("file2", help="第二個 CSV 檔案路徑")
    parser.add_argument(
        "--key",
        default="id",
        help="用來比對的主鍵欄位 (預設: id，如無主鍵可輸入 None)",
    )
    parser.add_argument(
        "--out", default=None, help="差異輸出檔案路徑 (例如 diff.csv)"
    )

    args = parser.parse_args()
    key = None if args.key.lower() == "none" else args.key
    compare_csv(args.file1, args.file2, key_col=key, output_diff=args.out)