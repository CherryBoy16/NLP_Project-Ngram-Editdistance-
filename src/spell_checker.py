class SpellChecker:
    def __init__(self, vocab_counts):
        self.vocab = vocab_counts  # Dictionary of {word: frequency}

    def edit_distance(self, s1, s2):
        """
        Standard Levenshtein Edit Distance (Insertion, Deletion, Substitution)
        """
        rows, cols = len(s1) + 1, len(s2) + 1
        dist = [[0 for _ in range(cols)] for _ in range(rows)]

        for i in range(rows): dist[i][0] = i
        for j in range(cols): dist[0][j] = j

        for i in range(1, rows):
            for j in range(1, cols):
                cost = 0 if s1[i-1] == s2[j-1] else 1
                # Weighted Edit Distance Concept: 
                # You could make 'cost' higher for keys far apart on the keyboard
                dist[i][j] = min(dist[i-1][j] + 1,      # Deletion
                                 dist[i][j-1] + 1,      # Insertion
                                 dist[i-1][j-1] + cost) # Substitution
        return dist[-1][-1]

    def noisy_channel_correct(self, word):
        """
        Noisy Channel Model: P(Correct|Error) = P(Error|Correct) * P(Correct)
        """
        if word in self.vocab: return word

        # Candidate Generation
        candidates = [w for w in self.vocab if self.edit_distance(word, w) <= 1]
        
        if not candidates:
            return word # No close match found
        
        # Ranking based on P(Correct) - which is the frequency in our corpus
        best_candidate = max(candidates, key=lambda w: self.vocab[w])
        return best_candidate