import sqlite3
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
from transformers import pipeline

# Initialize the text generation pipeline with distilgpt2
generator = pipeline("text-generation", model="distilgpt2")

def setup_database():
    conn = sqlite3.connect('ecommerce.db')
    conn.execute('''CREATE TABLE IF NOT EXISTS products (
        id INTEGER PRIMARY KEY,
        name TEXT,
        category TEXT,
        description TEXT
    )''')
    products = [(1, 'Laptop', 'Electronics', 'High performance laptop'),
                (2, 'Smartphone', 'Electronics', 'Latest smartphone'),
                (3, 'Book: Python', 'Books', 'Python programming book'),
                (4, 'Book: ML', 'Books', 'Machine learning book'),
                (5, 'T-shirt', 'Clothing', 'Cotton t-shirt'),
                (6, 'Jeans', 'Clothing', 'Blue jeans')]
    conn.executemany('INSERT OR IGNORE INTO products VALUES (?, ?, ?, ?)', products)

    conn.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY,
        name TEXT
    )''')
    users = [(1, 'User1'), (2, 'User2'), (3, 'User3')]
    conn.executemany('INSERT OR IGNORE INTO users VALUES (?, ?)', users)

    conn.execute('''CREATE TABLE IF NOT EXISTS interactions (
        user_id INTEGER,
        product_id INTEGER,
        rating INTEGER
    )''')
    interactions = [(1,1,5), (1,2,4), (1,3,3), (1,4,4),
                    (2,3,5), (2,4,5), (2,1,2), (2,2,3),
                    (3,5,4), (3,6,5), (3,2,3), (3,1,2)]
    conn.executemany('INSERT OR IGNORE INTO interactions VALUES (?, ?, ?)', interactions)
    conn.commit()
    return conn

def load_and_compute(conn):
    query = "SELECT user_id, product_id, rating FROM interactions"
    df = pd.read_sql_query(query, conn)
    # Aggregate duplicate (user_id, product_id) pairs by taking the mean rating
    df = df.groupby(['user_id', 'product_id']).mean().reset_index()
    rating_matrix = df.pivot(index='user_id', columns='product_id', values='rating').fillna(0)
    R = rating_matrix.to_numpy()
    item_distance = cdist(R.T, R.T, metric='cosine')
    item_similarity = 1 - item_distance
    abs_sim_sum = np.abs(item_similarity).sum(axis=1)
    abs_sim_sum[abs_sim_sum == 0] = 1  # Avoid division by zero
    pred = R.dot(item_similarity) / abs_sim_sum
    return rating_matrix, df, pred, item_similarity

def get_recommendations(user_id, conn, rating_matrix, pred, num_recs=3):
    if user_id not in rating_matrix.index:
        return []
    user_index = rating_matrix.index.get_loc(user_id)
    user_ratings = rating_matrix.iloc[user_index].to_numpy()
    user_pred = pred[user_index]
    unrated = np.where(user_ratings == 0)[0]
    if len(unrated) == 0:
        return []
    rec_indices = unrated[np.argsort(user_pred[unrated])[::-1]][:num_recs]
    rec_product_ids = rating_matrix.columns[rec_indices]
    return rec_product_ids

def explain_recommendation(user_id, product_id, conn, df, rating_matrix, item_similarity):
    if user_id not in rating_matrix.index:
        return "Recommended as a popular item for new users due to lack of behavior data."
    user_index = rating_matrix.index.get_loc(user_id)
    item_index = rating_matrix.columns.get_loc(product_id)
    sim_to_others = item_similarity[item_index]
    user_ratings_df = df[df['user_id'] == user_id]
    high_rated_ids = user_ratings_df[user_ratings_df['rating'] > 3]['product_id'].values
    if len(high_rated_ids) == 0:
        prompt = "Explain why a popular product is recommended to a new user with no specific behavior data."
    else:
        high_rated_indices = [rating_matrix.columns.get_loc(pid) for pid in high_rated_ids]
        similar_scores = sim_to_others[high_rated_indices]
        if len(similar_scores) == 0 or np.max(similar_scores) < 0.1:
            prompt = "Explain why a product is recommended to a user with general interests and no strong preferences."
        else:
            top_similar_index = high_rated_indices[np.argmax(similar_scores)]
            top_similar_id = rating_matrix.columns[top_similar_index]
            top_sim_name = conn.execute(f"SELECT name FROM products WHERE id={top_similar_id}").fetchone()[0]
            prod_name = conn.execute(f"SELECT name FROM products WHERE id={product_id}").fetchone()[0]
            prompt = f"Explain why product {prod_name} is recommended to this user based on their behavior: high ratings for {top_sim_name}."
    
    # Generate explanation with Hugging Face model
    response = generator(prompt, max_length=50, num_return_sequences=1, truncation=True)
    return response[0]['generated_text']

def api_get_recommendations(user_id, num_recs=3):
    conn = setup_database()
    rating_matrix, df, pred, item_similarity = load_and_compute(conn)
    recs = get_recommendations(user_id, conn, rating_matrix, pred, num_recs)
    results = []
    for rec in recs:
        explanation = explain_recommendation(user_id, rec, conn, df, rating_matrix, item_similarity)
        prod_details = conn.execute(f"SELECT * FROM products WHERE id={rec}").fetchone()
        results.append({
            'product_id': rec,
            'name': prod_details[1],
            'category': prod_details[2],
            'description': prod_details[3],
            'explanation': explanation
        })
    conn.close()
    return results

def dashboard():
    user_id = int(input("Enter user ID (e.g., 1): "))
    recs = api_get_recommendations(user_id, 2)
    print(f"\nRecommendations for User {user_id}:")
    for rec in recs:
        print(f"- {rec['name']} ({rec['category']}): {rec['description']}")
        print(f"  Why this product? {rec['explanation']}\n")

if __name__ == "__main__":
    dashboard()