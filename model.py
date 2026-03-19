import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("MODEL FILE RUN HO RAHI HAI")

movies = pd.read_csv("movies.csv")

print(movies.head())

cv = CountVectorizer()
matrix = cv.fit_transform(movies['genres'])

similarity = cosine_similarity(matrix)

def recommend(movie_name):
    movie_name = movie_name.lower()
    
    for i in movies['title']:
        if movie_name in i.lower():
            index = movies[movies['title'] == i].index[0]
            
            distances = similarity[index]
            
            movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
            
            return [movies.iloc[i[0]].title for i in movie_list]
    
    return ["Movie not found"]