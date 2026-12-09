from datasets import load_dataset
from haystack import Document 
import random

# be sure to install the 'haystack-ai package', not 'haystack' - completely different package, won't work otherwise

# simplifies the qas answer part - strips it down to the actual answer
def extract_gold_answers(answer_group):
    answers = answer_group["answer"]
    gold_answers = []

    for answer in answers:

        # here the program tries to look for the actual field that contains the answer
        # if it's unanswerable -> skip
        # otherwise it checks the free_form_answer, extractive_spans and yes_no fields in this order 
        # and runs with the first one that's present

        if answer["unanswerable"] == True:
            continue

        free_form = answer["free_form_answer"].strip()
        if free_form:
            gold_answers.append(free_form)
            continue

        if answer["extractive_spans"]:
            spans = []
            for span in answer["extractive_spans"]:
                if span.strip():
                    spans.append(span.strip())

            if spans:
                gold_answers.append(" ".join(spans))

            continue

        boolean_answer = answer["yes_no"]
        if boolean_answer is not None:
            gold_answers.append("Yes" if boolean_answer else "No")

    return list(dict.fromkeys(gold_answers)) # trick for deleting duplicates without messing up the order

# turns paper paragraphs into a list of Document objects
def paper_to_documents(paper):

    documents = []

    section_names = paper["full_text"]["section_name"]
    paragraphs_obj = paper["full_text"]["paragraphs"]

    for section_name, paragraphs in zip(section_names, paragraphs_obj):

        for i, subparagraph in enumerate(paragraphs):
            
            clean_par = subparagraph.strip()
            
            if not clean_par:
                continue
            
            meta = {
                "paper_id" : paper["id"],
                "title" : paper["title"],
                "section" : section_name or "",
                "paragraph_idx" : i,
            }

            document = Document(content = clean_par, meta = meta)
            documents.append(document)

    return documents

# simplifies the qas part - removes unnecessary fields, calls extract_gold_answers to further streamline things
def paper_to_qa_pairs(paper):

    qas = paper["qas"]
    qas_with_gold = []

    for question_id, question, answers in zip(qas["question_id"], qas["question"], qas["answers"]):
        gold_answers = extract_gold_answers(answers)
        
        if not gold_answers:
            continue

        qa_item = {
            "question_id" : question_id,
            "paper_id" : paper["id"],
            "question" : question.strip(),
            "gold_answers" : gold_answers,
        }

        qas_with_gold.append(qa_item)

    return qas_with_gold

# main function for loading the dataset
def load_qasper_data(num_questions=50, seed=42):

    dataset = load_dataset("allenai/qasper", split="validation", revision="refs/convert/parquet")

    all_documents = []
    all_qas = []

    for paper in dataset:
        documents = paper_to_documents(paper)
        all_documents.extend(documents)

        qas = paper_to_qa_pairs(paper)
        all_qas.extend(qas)

    all_qas.sort(key=lambda item: item["question_id"])
    rng = random.Random(seed)

    true_num_of_questions = min(num_questions, len(all_qas))
    qas_sample = rng.sample(all_qas, true_num_of_questions)
    return all_documents, qas_sample


# a little check to see if it worked corretly
if __name__ == "__main__":
    docs, qas = load_qasper_data(num_questions=50, seed=42)
    print(f"Total documents: {len(docs)}")
    print(f"Sampled questions: {len(qas)}")
    print("First QA item:", qas[0])

