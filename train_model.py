import pandas as pd
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

# =========================
# 1. Load datasets
# =========================
movies = pd.read_csv(r"C:\Users\ayush\Downloads\tmdb_5000_movies.csv.zip", encoding='latin1')
credits = pd.read_csv(r"C:\Users\ayush\Downloads\tmdb_5000_credits.csv.zip", encoding='latin1')

# Merge on title
movies = movies.merge(credits, on='title')

# Keep only required columns
movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]

# Drop rows with missing essential data
movies.dropna(subset=['overview', 'genres', 'keywords', 'cast', 'crew'], inplace=True)

# =========================
# 2. Helper functions
# =========================
def convert(obj):
    """Extract 'name' from a list of dictionaries"""
    if pd.isna(obj):
        return []
    try:
        return [i['name'] for i in ast.literal_eval(obj)]
    except:
        return []

def convert_cast(obj):
    """Take only first 3 cast members"""
    if pd.isna(obj):
        return []
    try:
        return [i['name'] for i in ast.literal_eval(obj)[:3]]
    except:
        return []

def fetch_director(obj):
    """Fetch director name from crew"""
    if pd.isna(obj):
        return []
    try:
        for i in ast.literal_eval(obj):
            if i['job'] == 'Director':
                return [i['name']]
    except:
        return []
    return []

def collapse(L):
    """Remove spaces in multi-word names"""
    return [i.replace(" ", "") for i in L]

# =========================
# 3. Apply transformations
# =========================
movies['genres'] = movies['genres'].apply(convert).apply(collapse)
movies['keywords'] = movies['keywords'].apply(convert).apply(collapse)
movies['cast'] = movies['cast'].apply(convert_cast).apply(collapse)
movies['crew'] = movies['crew'].apply(fetch_director).apply(collapse)

# Split overview into words
movies['overview'] = movies['overview'].apply(lambda x: x.split())

# =========================
# 4. Create tags column
# =========================
movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']

# New dataframe for model
new_df = movies[['movie_id', 'title', 'tags']].copy()

# Join list into a single string & lowercase
new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x).lower())

# =========================
# 5. Vectorization
# =========================
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()

# =========================
# 6. Similarity Matrix
# =========================
similarity = cosine_similarity(vectors)

# =========================
# 7. Save processed data
# =========================
pickle.dump(new_df, open('movies.pkl', 'wb'))
pickle.dump(similarity, open('similarity.pkl', 'wb'))

print("✅ Model training complete! Files saved: movies.pkl, similarity.pkl")
