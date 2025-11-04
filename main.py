import os
import pandas as pd
from neo4j import GraphDatabase
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score
import numpy as np


uri = 'neo4j://127.0.0.1:7687'
user = 'neo4j'
password = 'dani2013'
driver = GraphDatabase.driver(uri, auth=(user, password))

geneXdata = 100

movies = pd.read_csv('movies.csv')
ratings = pd.read_csv('ratings.csv')



def run_query(query, parameters=None):
    """Executa um comando Cypher no Neo4j."""
    with driver.session() as session:
        session.run(query, parameters or {})


count = 0
for _, row in movies.head(geneXdata).iterrows():
  if count >= geneXdata:
    break
  query = """
  MERGE (m:Movie {movieId: $movieId})
  SET m.title = $title
  """
  run_query(query, {"movieId": int(row.movieId), "title": row.title})
  count+=1


for _, row in movies.head(geneXdata).iterrows():
    genres = row.genres.split("|")  #separa os gêneros por '|'
    for genre in genres:
        query = """
        MERGE (g:Genre {name: $genre})
        WITH g
        MATCH (m:Movie {movieId: $movieId})
        MERGE (m)-[:HAS_GENRE]->(g)
        """
        run_query(query, {"genre": genre, "movieId": int(row.movieId)})

user_ids = ratings["userId"].unique()
for uid in user_ids:
    query = "MERGE (:User {userId: $userId})"
    run_query(query, {"userId": int(uid)})



for _, row in ratings.head(geneXdata).iterrows():
    query = """
    MATCH (u:User {userId: $userId})
    MATCH (m:Movie {movieId: $movieId})
    MERGE (u)-[r:RATED]->(m)
    SET r.rating = $rating
    """
    run_query(query, {
        "userId": int(row.userId),
        "movieId": int(row.movieId),
        "rating": float(row.rating)
    })


query = """
MATCH (u:User)-[r:RATED]->(m:Movie)
RETURN u.userId AS User, m.title AS Movie, r.rating AS Rating
LIMIT 10
"""
with driver.session() as session:
    results = session.run(query)
    print("\nExemplo de dados criados no grafo:\n")
    for record in results:
        print(record)


def run_query(query, parameters=None):
    try:
        with driver.session() as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]
    except Exception as e:
        print("Erro ao executar query:", e)
        return []  #retorna lista vazia em vez de None

#Teste de conexão
print(run_query("RETURN 'conectado' AS status"))

#Consulta: quantos filmes de comédia o usuário 1 avaliou com nota >= 4
user_id = 1
query = """
MATCH (u:User {userId: $userId})-[r:RATED]->(m:Movie)-[:HAS_GENRE]->(g:Genre {name: 'Comedy'})
WHERE r.rating >= 4
RETURN COUNT(m) AS filmes_comedia_avaliados, COLLECT(m.title) AS titulos
"""

result = run_query(query, {"userId": user_id})

for record in result:
    print(f"O usuário {user_id} avaliou {record['filmes_comedia_avaliados']} filmes de comédia com nota >= 4.")
    print("Títulos:", record['titulos'])

ratings_matrix = ratings.pivot_table(index='userId', columns='movieId', values='rating')

correlations = ratings_matrix.corr(method='pearson')

edges = []
for i in correlations.columns:
    for j in correlations.columns:
        if i != j:
            corr_value = correlations.loc[i, j]
            #só adiciona se a correlação for significativa
            if pd.notna(corr_value) and abs(corr_value) > 0.5:
                edges.append((int(i), int(j), float(corr_value)))


query = """
UNWIND $pairs AS pair
MATCH (m1:Movie {movieId: pair[0]}), (m2:Movie {movieId: pair[1]})
MERGE (m1)-[s:SIMILAR]->(m2)
SET s.corr = pair[2]
"""

#limitar para testar
run_query(query, {"pairs": edges[:geneXdata]})

print(f"{len(edges[:geneXdata])} relações SIMILAR criadas.")

train, test = train_test_split(ratings, test_size=0.2, random_state=42)

movie_mean = train.groupby('movieId')['rating'].mean()

test['predicted_rating'] = test['movieId'].map(movie_mean)


threshold = 4.0
test['true_like'] = test['rating'] >= threshold
test['pred_like'] = test['predicted_rating'] >= threshold

precision = precision_score(test['true_like'], test['pred_like'])
recall = recall_score(test['true_like'], test['pred_like'])

print(f"Precisão: {precision:.2f}")
print(f"Recall: {recall:.2f}")
