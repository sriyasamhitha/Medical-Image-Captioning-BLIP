from nltk.translate.bleu_score import sentence_bleu

def evaluate(predictions, references):
    scores = []
    for pred, ref in zip(predictions, references):
        score = sentence_bleu([ref.split()], pred.split())
        scores.append(score)
    return sum(scores)/len(scores)
