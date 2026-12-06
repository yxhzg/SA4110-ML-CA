import string
import pandas as pd
import nltk
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# download NLTK requirment resource 
nltk.download('stopwords') # is used to delete the unmeaningful word like : a, an, the
nltk.download('wordnet')
nltk.download('omw-1.4')



lemmatizer = WordNetLemmatizer()

#extract usual unmeaningful word like a, an, the
stop_words = stopwords.words('english')

from pathlib import Path

csv_path = Path(r"C:\Users\ASUS\PycharmProjects\SA4110\CAproject\data\original_cleaned.csv")
if not csv_path.exists():
    csv_path = Path(__file__).resolve().parent / "original_cleaned.csv"

df = pd.read_csv(csv_path)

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

# --------------------------------TF-IDF--------------------------------------
tfidf = TfidfVectorizer()

tfidf_matrix = tfidf.fit_transform(
    nlp_df["Cleaned_Text"]
)

print("TF-IDF Matrix Shape:", tfidf_matrix.shape)

tfidf_vocab = tfidf.get_feature_names_out()

review_names = []

for i in range(5):
    review_names.append(f"Review {i+1}")
    
tfidf_df = pd.DataFrame(
    tfidf_matrix[:5].toarray(),
    columns=tfidf_vocab,
    index=review_names
)

# Select words that appear in the first 5 reviews
selected_words = tfidf_df.columns[
    tfidf_df.sum(axis=0) > 0
]

print(tfidf_df[selected_words[:20]].round(3))

tfidf_vocab = tfidf.get_feature_names_out()

tfidf_scores = np.asarray(tfidf_matrix.mean(axis=0)).flatten()

word_tfidf = pd.Series(
    tfidf_scores,
    index=tfidf_vocab
)

word_tfidf = word_tfidf.sort_values(ascending=False)

print(word_tfidf.head(20))


#-------------------------cosine similarity-------------------------
# Select the first review
query_index = 0

# Calculate cosine similarity
similarity = cosine_similarity(
    tfidf_matrix[query_index:query_index+1],
    tfidf_matrix
)

print(similarity.shape)

similarity_scores = pd.Series(
    similarity.flatten(),
    index=range(len(nlp_df))
)

print(similarity_scores.head(10))

# Exclude the query review itself
similarity_scores = similarity_scores.drop(query_index)

# Sort by similarity
similarity_scores = similarity_scores.sort_values(
    ascending=False
)

# Get top 5 similar reviews
top_5 = similarity_scores.head(5)

print("Original Review:")
print(nlp_df["Review Text"].iloc[query_index])

print("\nTop 5 Similar Reviews:")

for idx, score in top_5.items():
    print("\nSimilarity Score:", round(score, 3))
    print(nlp_df["Review Text"].iloc[idx])
    
# Select first 10 reviews
sample_tfidf = tfidf_matrix[:10]

# Calculate similarity matrix
similarity_matrix = cosine_similarity(
    sample_tfidf
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    similarity_matrix,
    annot=True,
    fmt=".2f",
    cmap="Blues"
)

plt.title("Cosine Similarity Between 10 Customer Reviews")
plt.xlabel("Review")
plt.ylabel("Review")

plt.tight_layout()
plt.show()