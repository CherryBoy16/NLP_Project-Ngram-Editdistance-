from collections import Counter, defaultdict


class NGramModel:
    def __init__(self, n=2):
        self.n = n
        self.unigrams = Counter()
        self.ngrams = defaultdict(Counter)

    def train(self, tokens):
        # Count unigrams
        self.unigrams.update(tokens)

        # Count ngrams
        for i in range(len(tokens) - self.n + 1):
            context = tuple(tokens[i:i + self.n - 1])
            word = tokens[i + self.n - 1]
            self.ngrams[context][word] += 1

    def get_probability(self, context, word):
        context = tuple(context) if isinstance(context, list) else (context,)

        if context not in self.ngrams:
            return 0.0

        context_count = sum(self.ngrams[context].values())
        word_count = self.ngrams[context][word]

        if context_count == 0:
            return 0.0

        return word_count / context_count
