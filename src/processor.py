import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download data if not already present
nltk.download('punkt')
nltk.download('stopwords')

class TextProcessor:
    def __init__(self, language='english'):
        self.stop_words = set(stopwords.words(language))

    def basic_pipeline(self, text):
        """
        Complete processing pipeline: Normalization -> Tokenization -> Stopword Removal
        """
        # 1. Normalization: Lowercase and remove punctuation/numbers
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text) 
        
        # 2. Tokenization: Split into individual words
        tokens = word_tokenize(text)
        
        # 3. Stopword Removal: Remove common words that add little info
        filtered_tokens = [w for w in tokens if w not in self.stop_words]
        
        return filtered_tokens

    def subword_tokenize(self, word):
        """
        Simple Subword Tokenization example (Simulating BPE logic)
        """
        # In a real project, you'd use Byte Pair Encoding. 
        # Here we show the concept by splitting words into 3-character chunks.
        return [word[i:i+3] for i in range(0, len(word), 3)]