import os,sys
from src.processor import TextProcessor
from src.lang_model import NGramModel
from src.spell_checker import SpellChecker
from src.evaluator import Evaluator
def main():
    print("===========================================")
    print("===========================================\n")
    tp=TextProcessor()
    lm=NGramModel(n=2)
    print("[1/4] Loading and Processing Trainning Data...")
    corpus_path=os.path.join('data','corpus.txt')
    if os.path.exists(corpus_path):
        try:
            with open(corpus_path,'r',encoding='utf-8') as  f:
                training_data=f.read()
            line_count=len(training_data.splitlines())
            print(f"--- Successfully loaded{line_count} lines from corpus.txt---")
        except Exception as e:
            print("ERROR while loading or processing corpus:", e)
            sys.exit(1)
    else:
        print("Warning: data/corpus.txt not found")
        print("Please ensure your 11,158 line file is in the 'data' folder")
        training_data="natural language processing and machine learning are parts of ai."
    tokens=tp.basic_pipeline(training_data)
    print(f"---Total tokens processed:{len(tokens)}---")
    print("[2/4]Trainning N-gram Model & Applying Laplace Smoothing...")
    lm.train(tokens)
    sc=SpellChecker(lm.unigrams)
    ev=Evaluator()
    print("[3/4] system ready!\n")
    while True:
        print("-"*50)
        user_input=input("Enter a messy sentence (or 'q' to quit): ")
        if user_input.lower()=='q':
            break
        if not user_input.strip():
            continue
        raw_tokens=user_input.lower().split()
        print(f"/n>Raw input tokens:{raw_tokens}")
        corrected=[]
        for word in raw_tokens:
            suggestion=sc.noisy_channel_correct(word)
            corrected.append(suggestion)
        corrected_sentence="".join(corrected)
        print(f">After Correction:{corrected_sentence}")
        last_word=corrected[-1]
        if last_word in lm.ngrams:
            next_word_counts=lm.ngrams[last_word].most_common(5)
            suggestion=[w[0] for w in next_word_counts]
            print(f">Next word suggestions for '{last_word}':{suggestion}")
        else:
            print(f">No prediction context found for '{last_word}'.")
        ppl=ev.calc_perplexity(lm,tokens[:1000])
        print(f">Current model perplexity:{ppl:.2f}")
if __name__=="__main__":
    main()



