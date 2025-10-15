import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Carregar ratings
ratings = pd.read_csv("ratings.csv")

# Criar matriz usuário-filme
user_movie_matrix = ratings.pivot_table(index='userId', columns='movieId', values='rating')

# Substituir NaN por 0
user_movie_matrix.fillna(0, inplace=True)

# Calcular similaridade entre usuários
similarity = cosine_similarity(user_movie_matrix)

# Converter em DataFrame
similarity_df = pd.DataFrame(similarity, index=user_movie_matrix.index, columns=user_movie_matrix.index)
