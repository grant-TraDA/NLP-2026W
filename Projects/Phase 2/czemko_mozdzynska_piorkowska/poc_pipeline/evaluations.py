import re
import string
from collections import Counter

def normalize_answer(text):
    if not text:
        return ""
    lower = text.lower()
    no_punctuation = lower.translate(str.maketrans("", "", string.punctuation))
    articles_removed = re.sub(r"\b(a|an|the)\b", " ", no_punctuation) # removes 'a', 'an', 'the'
    return " ".join(articles_removed.split())

def token_f1(predicted, ground_truth):
    norm_pred = normalize_answer(predicted).split()
    norm_gt = normalize_answer(ground_truth).split()

    # if both are missing
    if not norm_pred and not norm_gt:
        return 1.0
    # if one is missing and the other present
    if not norm_pred or not norm_gt:
        return 0.0
    
    overlap = Counter(norm_pred) & Counter(norm_gt)
    summed_overlap = sum(overlap.values())

    if summed_overlap == 0:
        return 0.0

    precision = summed_overlap / len(norm_pred)
    recall = summed_overlap / len(norm_gt)

    return ( 2 * precision * recall ) / ( precision + recall )
    

def max_token_f1(predicted, ground_truths):

    if not ground_truths:
        return 0.0

    max_f1 = 0.0

    for gt in ground_truths:

        tf1 = token_f1(predicted, gt)
        if tf1 > max_f1:
            max_f1 = tf1

    return max_f1


if __name__ == "__main__":
    predicted = "Very COOL test"
    ground_truth = ["very cool test"]

    score = max_token_f1(predicted, ground_truth)

    print(f"Predicted: \"{predicted}\", Ground Truth: \"{ground_truth}\", score: {score} ")