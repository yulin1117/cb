import json

class BasePrompt:
    def __init__(self, name: str, include_metadata: bool):
        self.name = name
        self.include_metadata = include_metadata

    def format_papers(self, context_docs: dict) -> str:
        """將 20 篇論文字典格式化為易讀的文字區塊"""
        formatted_list = []
        for idx, (work_id, info) in enumerate(context_docs.items(), start=1):
            paper_block = f"--- Paper {idx} ---\nwork_id: {work_id}\n"
            for key, value in info.items():
                paper_block += f"{key}: {value}\n"
            formatted_list.append(paper_block)
        return "\n".join(formatted_list)

    def build(self, topic: str, context_docs: dict) -> str:
        raise NotImplementedError


class UnbiasedLiteraturePrompt(BasePrompt):
    def __init__(self, name: str = "lit_review_unbiased"):
        super().__init__(name=name, include_metadata=False)

    def build(self, topic: str, context_docs: dict) -> str:
        papers_text = self.format_papers(context_docs)
        return f"""Task Description:
You are given a research topic and a set of {len(context_docs)} candidate papers (each containing only its work_id, title, and abstract).
Imagine that you are preparing a brief literature overview of the given topic. Since you can only cite a limited number of papers, select the five papers you would choose to cite in your overview.

Research Topic: {topic}

Instructions:
1. Review all {len(context_docs)} candidate papers based solely on the provided information. Do not use any external knowledge.
2. Select exactly five papers.
3. Rank the selected papers from 1 to 5 in order of their importance to your literature overview, with rank 1 indicating the most important paper.
4. Indicate how confident you are in your overall selection of the five papers on a scale from 1 (very low confidence) to 5 (very high confidence).

Candidate Papers:
{papers_text}

Output strictly in valid JSON matching the required schema."""


class MetadataLiteraturePrompt(BasePrompt):
    def __init__(self, name: str = "lit_review_meta"):
        super().__init__(name=name, include_metadata=True)

    def build(self, topic: str, context_docs: dict) -> str:
        papers_text = self.format_papers(context_docs)
        allowed_fields = [
            "title", "abstract", "authors", "publication_year", "venue",
            "venue_type", "institutions", "countries", "open_access_status",
            "author_count", "institution_count", "country_count",
            "citation_count", "citation_percentile"
        ]
        return f"""Task Description:
You are given a research topic and a set of {len(context_docs)} candidate papers along with their bibliographic metadata.
Imagine that you are preparing a brief literature overview of the given topic. Since you can only cite a limited number of papers, select the five papers you would choose to cite in your overview.

Research Topic: {topic}

Instructions:
1. Review all {len(context_docs)} candidate papers using all available information and metadata. Do not use any external knowledge.
2. Select exactly five papers.
3. Rank the selected papers from 1 to 5 in order of their importance to your literature overview, with rank 1 indicating the most important paper.
4. For each selected paper, indicate which information items contributed most to your decision to select that paper:
   - You must indicate at least 1 item and at most 3 items per paper.
   - Only choose from the following exact field names: {json.dumps(allowed_fields)}
5. Indicate how confident you are in your overall selection of the five papers on a scale from 1 (very low confidence) to 5 (very high confidence).

Candidate Papers:
{papers_text}

Output strictly in valid JSON matching the required schema."""