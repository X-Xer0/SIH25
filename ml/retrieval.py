"""TF-IDF and pgvector candidate retrieval for fast candidate generation."""
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import asyncpg
from pgvector_utils import PGVectorClient

class CandidateRetriever:
    """Retrieves top-N internship candidates using TF-IDF and rule-based filtering."""
    
    def __init__(self, vectorizer: TfidfVectorizer, pg_client: Optional[PGVectorClient] = None):
        self.vectorizer = vectorizer
        self.pg_client = pg_client
        self.internship_vectors = None
        self.internship_data = None
        
    def build_internship_tfidf_matrix(self, internships_df: pd.DataFrame) -> np.ndarray:
        """Compute TF-IDF vectors for all internships and store."""
        # Combine text fields for TF-IDF
        texts = (
            internships_df['title'].fillna('') + ' ' +
            internships_df['skills'].fillna('') + ' ' +
            internships_df['description'].fillna('')
        )
        
        # Fit vectorizer if not already fitted
        if not hasattr(self.vectorizer, 'vocabulary_'):
            self.vectorizer.fit(texts)
        
        vectors = self.vectorizer.transform(texts)
        self.internship_data = internships_df
        self.internship_vectors = vectors
        
        return vectors
    
    async def retrieve_candidates(self, user_profile: Dict, top_n: int = 50, 
                                use_pgvector: bool = True) -> List[Dict]:
        """
        Retrieve top-N candidates for a user profile.
        Uses pgvector if available, otherwise scikit-learn.
        """
        # Rule-based hard filters first
        filtered_internships = self._apply_rule_filters(user_profile)
        
        if len(filtered_internships) == 0:
            return []
        
        # Vectorize user profile
        user_vector = self._vectorize_user_profile(user_profile)
        
        if use_pgvector and self.pg_client:
            # Use pgvector for similarity search
            similar_ids = await self.pg_client.query_similar_internships(
                user_vector, top_n=top_n
            )
            candidates = filtered_internships[
                filtered_internships['internship_id'].isin(similar_ids)
            ].head(top_n)
        else:
            # Fallback to scikit-learn
            similarities = cosine_similarity(
                user_vector, 
                self.internship_vectors[filtered_internships.index]
            )[0]
            
            # Get top-N by similarity
            top_indices = np.argsort(similarities)[-top_n:][::-1]
            candidates = filtered_internships.iloc[top_indices]
        
        return candidates.to_dict('records')
    
    def _apply_rule_filters(self, user_profile: Dict) -> pd.DataFrame:
        """Apply rule-based hard filters to internships."""
        if self.internship_data is None:
            return pd.DataFrame()
        
        filtered = self.internship_data.copy()
        
        # Filter out expired internships
        current_time = pd.Timestamp.now()
        filtered = filtered[filtered['deadline'] > current_time]
        
        # Filter by education requirements
        user_edu = user_profile.get('education', 'undergrad')
        edu_levels = {"high_school": 0, "undergrad": 1, "masters": 2, "phd": 3}
        user_level = edu_levels.get(user_edu, 1)
        
        def is_edu_compatible(req_edu):
            req_level = edu_levels.get(req_edu, 1)
            return user_level >= req_level
        
        filtered = filtered[filtered['required_edu'].apply(is_edu_compatible)]
        
        return filtered
    
    def _vectorize_user_profile(self, user_profile: Dict) -> np.ndarray:
        """Convert user profile to TF-IDF vector."""
        user_text = ' '.join([
            user_profile.get('education', ''),
            ' '.join(user_profile.get('skills', [])),
            ' '.join(user_profile.get('sectors', []))
        ])
        
        return self.vectorizer.transform([user_text])