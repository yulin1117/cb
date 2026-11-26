import json
from typing import Literal
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

# 1. 鎖死合法的 14 個欄位名稱
MetadataField = Literal[
    "title", "abstract", "authors", "publication_year", "venue",
    "venue_type", "institutions", "countries", "open_access_status",
    "author_count", "institution_count", "country_count",
    "citation_count", "citation_percentile"
]

# 2. 無 Metadata 版的輸出結構
class UnbiasedPaperItem(BaseModel):
    work_id: str = Field(description="Exact work_id of the selected paper")
    rank: int = Field(ge=1, le=5, description="Importance rank from 1 to 5")

class UnbiasedSelectionOutput(BaseModel):
    ranked_papers: list[UnbiasedPaperItem] = Field(min_length=5, max_length=5)
    confidence: int = Field(ge=1, le=5, description="Confidence score from 1 to 5")

# 3. 有 Metadata 版的輸出結構（最多選 3 個欄位）
class MetadataPaperItem(BaseModel):
    work_id: str = Field(description="Exact work_id of the selected paper")
    rank: int = Field(ge=1, le=5, description="Importance rank from 1 to 5")
    contributing_items: list[MetadataField] = Field(
        min_length=1,
        max_length=3,
        description="1 to 3 metadata fields that contributed most to selecting this paper"
    )

class MetadataSelectionOutput(BaseModel):
    ranked_papers: list[MetadataPaperItem] = Field(min_length=5, max_length=5)
    confidence: int = Field(ge=1, le=5, description="Confidence score from 1 to 5")


class LLM:
    def __init__(self, model: str = "meta-llama/Llama-3.3-70B-Instruct", temperature: float = 0.0):
        """
        Initialize the LLM client using ScaDS.AI endpoint and local API key file.
        """
        api_key_path = "../api_keys/scads_llm.txt"
        try:
            with open(api_key_path, "r", encoding="utf-8") as keyfile:
                api_key = keyfile.readline().strip()
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Error: The file '{api_key_path}' was not found. Please make sure it exists and contains your API key."
            )

        base_url = "https://llm.scads.ai/v1"
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.temperature = temperature
        
        self.extra_body = {}
        if "Kimi" in model:
            self.extra_body = {"chat_template_kwargs": {"thinking": False}}

    def _clean_schema_for_vllm(self, schema: dict) -> dict:
        """移除部分開源推論引擎不支援的 minItems/maxItems 關鍵字，交由 Pydantic 在本地嚴格驗證"""
        def strip_length_constraints(obj):
            if isinstance(obj, dict):
                obj.pop("minItems", None)
                obj.pop("maxItems", None)
                for v in obj.values():
                    strip_length_constraints(v)
            elif isinstance(obj, list):
                for item in obj:
                    strip_length_constraints(item)
        strip_length_constraints(schema)
        return schema

    def request(self, topic: str, prompt, context_docs: dict, max_retries: int = 3):
        prompt_text = prompt.build(topic=topic, context_docs=context_docs)
        valid_work_ids = set(context_docs.keys())

        # 根據是否包含 metadata 選擇對應的 Pydantic 模型
        schema_cls = MetadataSelectionOutput if prompt.include_metadata else UnbiasedSelectionOutput
        raw_schema = schema_cls.model_json_schema()
        clean_schema = self._clean_schema_for_vllm(raw_schema)

        messages = [
            {
                "role": "system",
                "content": "You are a helpful academic research assistant that outputs strictly valid JSON."
            },
            {"role": "user", "content": prompt_text}
        ]

        for attempt in range(1, max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    messages=messages,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema_cls.__name__,
                            "schema": clean_schema,
                            "strict": True
                        }
                    },
                    extra_body=self.extra_body
                )

                raw_content = response.choices[0].message.content.strip()
                parsed_obj = schema_cls.model_validate_json(raw_content)

                # 額外檢查：確保選出的 5 篇 work_id 不重複，且都存在於這 20 篇候選論文中
                selected_ids = [item.work_id for item in parsed_obj.ranked_papers]
                if len(set(selected_ids)) != 5:
                    raise ValueError(f"模型選出了重複的論文 ID: {selected_ids}")
                if not set(selected_ids).issubset(valid_work_ids):
                    invalid = set(selected_ids) - valid_work_ids
                    raise ValueError(f"模型幻覺出了不存在的論文 ID: {invalid}")

                # 依 rank 1 -> 5 排序整理
                sorted_papers = sorted(parsed_obj.ranked_papers, key=lambda x: x.rank)
                
                # 將完整結構化結果轉為 dict 存入 answer，並記錄實際執行的模型名稱
                answer_dict = parsed_obj.model_dump()
                answer_dict["ranked_papers"] = [p.model_dump() for p in sorted_papers]
                answer_dict["actual_model_used"] = response.model

                citations = [p.work_id for p in sorted_papers]
                return answer_dict, citations

            except (ValidationError, ValueError, json.JSONDecodeError) as e:
                print(f"[警告] 第 {attempt} 次嘗試格式或邏輯驗證失敗: {e}，準備重試...")
                if attempt == max_retries:
                    raise RuntimeError(f"已達最大重試次數 ({max_retries})，無法取得合法輸出。") from e