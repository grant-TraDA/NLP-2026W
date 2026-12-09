
import csv
import shutil
from pathlib import Path
from collections import Counter

# Selected papers from the sampling stage
csv_path = Path("outputs/sample64/papers.csv")

# Original extracted paper texts
source_dir = Path("data/text/pypdf")

# Isolated input for the LLM judge
target_dir = Path("data/text/llm_sample64")
target_dir.mkdir(parents=True, exist_ok=True)

with open(csv_path, encoding="utf-8") as f:
    papers = list(csv.DictReader(f))

# Only successfully extracted papers
papers = [p for p in papers if p["status"] == "ok"]

counts = Counter(p["year"] for p in papers)

print("Papers per year:", dict(counts))

# Verify the sample before grading
assert len(papers) == 64, f"Expected 64 papers, found {len(papers)}"
assert all(counts[str(y)] == 16 for y in [2021, 2022, 2024, 2025])

for paper in papers:
    paper_id = paper["anthology_id"]
    source = source_dir / f"{paper_id}.json"
    target = target_dir / f"{paper_id}.json"

    if not source.exists():
        raise FileNotFoundError(f"Missing extracted text: {source}")

    shutil.copy2(source, target)

assert len(list(target_dir.glob("*.json"))) == 64

print("Successfully prepared exactly 64 papers.")
print("LLM input folder:", target_dir)
