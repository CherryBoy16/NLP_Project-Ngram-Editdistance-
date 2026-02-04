import math
class Evaluator:
    @staticmethod
    def calc_perplexity(model, test_tokens):
        """
        Calculate perplexity for a language model.

        Parameters:
        model : language model with a method get_probability(w1, w2)
        test_tokens : list of tokens from test data

        Returns:
        float : Perplexity score
        """

        log_sum = 0.0
        n = len(test_tokens)

        for i in range(1, n):
            prob = model.get_probability(test_tokens[i - 1], test_tokens[i])

            if prob <= 0:
                raise ValueError("Probabilities must be greater than 0.")

            log_sum += math.log2(prob)

        avg_log_prob = - (log_sum / (n - 1))
        return math.pow(2, avg_log_prob)
