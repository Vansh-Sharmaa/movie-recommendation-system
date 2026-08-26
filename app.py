import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set page config
st.set_page_config(page_title="Movie Recommender System", layout="wide")

st.title("🎥 Content-Based Movie Recommendation System")
st.markdown("Recommends movies based on metadata (genres, keywords, cast, crew, and overview).")

# Load data
@st.cache_data
def load_data():
    try:
        movie_dict = pickle.load(open('models/movie_dict.pkl', 'rb'))
        movies = pd.DataFrame(movie_dict)
        similarity = pickle.load(open('models/similarity.pkl', 'rb'))
        return movies, similarity
    except Exception as e:
        st.error(f"Error loading models: {e}. Please run the Jupyter Notebook or build_models.py first.")
        return None, None

movies, similarity = load_data()

if movies is not None:
    # Movie Selection
    st.header("Find Similar Movies")
    
    movie_list = movies['title'].values
    selected_movie = st.selectbox(
        "Type or select a movie from the dropdown",
        movie_list
    )

    if st.button('Show Recommendations'):
        try:
            # Recommender Logic
            movie_index = movies[movies['title'] == selected_movie].index[0]
            distances = similarity[movie_index]
            movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]

            st.subheader(f"Top 5 Recommended Movies for '{selected_movie}':")
            
            recommended_movies = []
            similarity_scores = []
            
            for i in movies_list:
                rec_movie = movies.iloc[i[0]].title
                score = i[1]
                recommended_movies.append(rec_movie)
                similarity_scores.append(score)
            
            # Display Recommendations
            for idx, movie in enumerate(recommended_movies):
                st.write(f"**{idx + 1}. {movie}** (Similarity: {similarity_scores[idx]:.3f})")

            st.markdown("---")
            
            # Visualization
            st.subheader("📊 Similarity Visualization")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Bar Chart
                st.markdown("**Similarity Scores**")
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.barplot(x=similarity_scores, y=recommended_movies, palette='viridis', ax=ax)
                ax.set_xlabel("Cosine Similarity")
                ax.set_title(f"Movies similar to {selected_movie}")
                ax.set_xlim(0, max(similarity_scores) + 0.1)
                
                # Add values on bars
                for index, value in enumerate(similarity_scores):
                    ax.text(value, index, f' {value:.3f}', va='center')
                    
                st.pyplot(fig)
                
            with col2:
                # Custom Heatmap
                st.markdown("**Similarity Heatmap**")
                # Create a mini similarity matrix for the target movie and recommended movies
                indices = [movie_index] + [i[0] for i in movies_list]
                labels = [selected_movie] + recommended_movies
                
                # Extract the square sub-matrix for these movies
                sub_sim = np.zeros((len(indices), len(indices)))
                for row_idx, i in enumerate(indices):
                    for col_idx, j in enumerate(indices):
                        sub_sim[row_idx, col_idx] = similarity[i][j]
                        
                fig2, ax2 = plt.subplots(figsize=(8, 6))
                sns.heatmap(sub_sim, annot=True, xticklabels=labels, yticklabels=labels, cmap='coolwarm', ax=ax2, fmt='.2f')
                ax2.set_title("Pairwise Similarity among Recommendations")
                st.pyplot(fig2)
                
        except Exception as e:
            st.error(f"An error occurred: {e}")
else:
    st.warning("Please ensure that the models directory exists with movie_dict.pkl and similarity.pkl. Run `build_models.py` to generate them.")
