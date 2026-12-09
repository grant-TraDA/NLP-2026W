from data_loader import load_qasper_data
from pipeline import rag_pipeline
from evaluations import max_token_f1
import time
import json
import os
import psutil

proc = psutil.Process(os.getpid())
def get_rss_mb():
    return proc.memory_info().rss / (1024 ** 2)
mem_start = get_rss_mb()
total_start_time = time.perf_counter()

num_questions=50
docs, qas = load_qasper_data(num_questions=num_questions, seed=42)
pipe = rag_pipeline(docs, top_matching=5)

index_time = time.perf_counter() - total_start_time
mem_after_index = get_rss_mb()

records = []
counter = 0

for qa in qas:

    start = time.perf_counter()
    
    question = qa["question"]
    gold_answers = qa["gold_answers"]
    result = pipe.run({"retriever": {"query": question}, "prompt_builder": {"question": question}}, include_outputs_from={"retriever"})
    
    end = time.perf_counter()

    answer_time = end - start
    reply = result["llm"]["replies"][0].text
    token_f1 = max_token_f1(reply, gold_answers)

    retrieved_docs = result["retriever"]["documents"]
    paper_hit = any(doc.meta["paper_id"] == qa["paper_id"] for doc in retrieved_docs)

    record = {
        "question" : question,
        "reply" : reply,
        "gold_answers" : gold_answers,
        "reply_time" : answer_time,
        "token_f1" : token_f1,
        "paper_hit" : paper_hit
    }

    records.append(record)

    counter += 1
    if counter % 10 == 0:
        print(f"Done with {counter} questions...")


with open("poc_predictions.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


f1_sum = 0
reply_time_sum = 0
hit_sum = 0

for record in records:
    f1_sum += record["token_f1"]
    reply_time_sum += record["reply_time"]
    if record["paper_hit"]:
        hit_sum += 1

mean_f1 = f1_sum / len(records)
mean_reply_time = reply_time_sum / len(records)
hit_rate = hit_sum / len(records)

print(f"Mean Token F1: {mean_f1:.4f}")
print(f"Mean Reply Time: {mean_reply_time:.2f}s")
print(f"Hit Rate: {hit_rate:.4f}")



mem_info = proc.memory_info()
peak_bytes = getattr(mem_info, "peak_rss", getattr(mem_info, "peak_wset", mem_info.rss))
peak_mem_mb = peak_bytes / (1024 ** 2)

print(f"Setup and Data Loading Time: {index_time:.2f}s")
print(f"Total Inference Time (over 50 questions): {reply_time_sum:.2f}s (On Average: {mean_reply_time:.2f}s per question)")
print(f"RAM Baseline: {mem_start:.1f} MB, Post-Data Loading: {mem_after_index:.1f} MB ({mem_after_index - mem_start:.1f} MB added)")
print(f"Peak Process RAM: {peak_mem_mb:.1f} MB")


summary = {
    "num_questions" : num_questions,
    "seed" : 42,
    "mean_token_f1" : round(mean_f1, 4),
    "paper_hit_rate" : round(hit_rate, 4),
    "mean_reply_time" : round(mean_reply_time, 4),
    "setup_time" : round(index_time, 2),
    "added_ram" : round(mem_after_index - mem_start, 1),
    "peak_ram" : round(peak_mem_mb, 1),
}

with open("poc_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)