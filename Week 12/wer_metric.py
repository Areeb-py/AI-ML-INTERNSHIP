"""Word Error Rate (WER): the standard score for speech-to-text.

WER = (substitutions + deletions + insertions) / number of words in the reference

It is the word-level edit distance (Levenshtein distance) divided by the length
of the correct transcript. 0 is perfect; it can exceed 1 if the model adds words.
"""
import re

import jiwer


def normalise(text):
    # Compare words, not formatting: lower case, no punctuation
    return re.sub(r"[^\w\s']", "", text.lower()).split()


def word_errors(reference, hypothesis):
    ref, hyp = normalise(reference), normalise(hypothesis)

    # d[i][j] = edits needed to turn the first i reference words into the first j hypothesis words
    d = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        d[i][0] = i                                  # delete all
    for j in range(len(hyp) + 1):
        d[0][j] = j                                  # insert all

    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            same = ref[i - 1] == hyp[j - 1]
            d[i][j] = min(
                d[i - 1][j] + 1,                     # deletion
                d[i][j - 1] + 1,                     # insertion
                d[i - 1][j - 1] + (0 if same else 1) # match or substitution
            )
    return d[len(ref)][len(hyp)], len(ref)


examples = [
    ("the cat sat on the mat", "the cat sat on the mat"),
    ("the cat sat on the mat", "the cat sat on a mat"),              # 1 substitution
    ("the cat sat on the mat", "the cat sat on mat"),                # 1 deletion
    ("the cat sat on the mat", "the big cat sat on the mat"),        # 1 insertion
    ("turn on the kitchen lights", "turn of the chicken light"),     # 3 substitutions
    ("Hello, World!", "hello world"),                                # only formatting differs
]

print(f"{'reference':<28}{'hypothesis':<30}{'errors':>7}{'WER':>7}{'jiwer':>7}")
for reference, hypothesis in examples:
    errors, length = word_errors(reference, hypothesis)
    ours = errors / length
    theirs = jiwer.wer(" ".join(normalise(reference)), " ".join(normalise(hypothesis)))
    print(f"{reference:<28}{hypothesis:<30}{errors:>7}{ours:>7.2f}{theirs:>7.2f}")

# Character Error Rate: the same idea on letters. Useful for languages without
# clear word boundaries and to see 'almost right' words.
print("\nCER example: 'kitchen' vs 'chicken' ->", round(jiwer.cer("kitchen", "chicken"), 3))
