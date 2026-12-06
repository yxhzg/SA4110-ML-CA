import string
import pandas as pd
import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
import matplotlib.pyplot as plt
import seaborn as sns

# download NLTK requirment resource 
nltk.download('stopwords') # is used to delete the unmeaningful word like : a, an, the
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')


# -------------------------------------BOW--------------------------------------
lemmatizer = WordNetLemmatizer()

#extract usual unmeaningful word like a, an, the
stop_words = stopwords.words('english')

df = pd.read_csv(
    r"C:\Users\ASUS\PycharmProjects\SA4110\CAproject\data\original_cleaned.csv"
)

print(df.shape)
print(df["Review Text"].head(10))
print(df["Review Text"].isna().sum())

nlp_df = df.dropna(subset = ["Review Text"]).copy()

print("Reviews after cleaning:", nlp_df.shape)

def process(text):
    # lowercase all the letter.
    text = text.lower()

    #string.punctuation represent the usual ASCII punctuation mark
    #here is use to make a transform table
    punc = str.maketrans('','',string.punctuation) #("character need to be replace","character you want","character you want to delete")

    
    text_no_pun = text.translate(punc)
    words = text_no_pun.split()
    words = [lemmatizer.lemmatize(word, 'v')
    for word in words if word not in stop_words]
    
    return ' '.join(words) # necessary to have space
    
nlp_df["Cleaned_Text"] = nlp_df["Review Text"].apply(process)

'''
print(
    nlp_df[["Review Text", "Cleaned_Text"]]
    .head(10)
    .to_string()
)
'''

bow = CountVectorizer()

bow_matrix = bow.fit_transform(
    nlp_df["Cleaned_Text"]
)

print(bow_matrix.shape)

vocab = bow.get_feature_names_out()

bow_df = pd.DataFrame(
    bow_matrix[:5].toarray(),
    columns=vocab,
    index=["Review 1", "Review 2", "Review 3", "Review 4", "Review 5"]
)

selected_words = bow_df.columns[bow_df.sum(axis=0)>0]

print(bow_df[selected_words[0:20]])

word_count = np.asarray(bow_matrix.sum(axis = 0)).flatten()
word_freq = pd.Series(
    word_count,
    index=vocab
)

word_freq = word_freq.sort_values(ascending=False)

print(word_freq.head(20))

