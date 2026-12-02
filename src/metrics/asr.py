def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, start=1):
        current = [i]
        for j, actual in enumerate(hypothesis, start=1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + (expected != actual)))
        previous = current
    return previous[-1]


class ErrorRate:
    def __init__(self, name, unit):
        if unit not in ("word", "character"):
            raise ValueError(f"Unknown error-rate unit {unit}")
        self.name = name
        self.unit = unit

    def __call__(self, predictions, texts, **kwargs):
        edits = total = 0
        for prediction, text in zip(predictions, texts):
            reference, hypothesis = text.upper().split(), prediction.upper().split()
            if self.unit == "character":
                reference, hypothesis = "".join(reference), "".join(hypothesis)
            edits += edit_distance(reference, hypothesis)
            total += len(reference)
        return edits / total, total
