"""Data loaders and synthetic data generator for training."""
import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any
import datetime
import random
from sklearn.utils import shuffle

class DataLoader:
    """Loads and processes internship, profile, and interaction data."""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
    
    def load_internships(self) -> pd.DataFrame:
        """Load internships data with basic validation."""
        try:
            df = pd.read_csv(f"{self.data_dir}/internships.csv")
            # Ensure required columns exist
            required_cols = ['internship_id', 'title', 'skills', 'sector', 'required_edu']
            for col in required_cols:
                if col not in df.columns:
                    df[col] = ""
            
            # Parse datetime columns
            for col in ['posted_at', 'deadline']:
                if col in df.columns:
                    df[col] = pd.to_datetime(df[col], errors='coerce')
            
            return df
        except FileNotFoundError:
            return self._generate_synthetic_internships()
    
    def load_profiles(self) -> pd.DataFrame:
        """Load user profiles data."""
        try:
            df = pd.read_csv(f"{self.data_dir}/profiles.csv")
            return df
        except FileNotFoundError:
            return self._generate_synthetic_profiles()
    
    def load_interactions(self) -> pd.DataFrame:
        """Load user interactions with weight mapping."""
        try:
            df = pd.read_csv(f"{self.data_dir}/interactions.csv")
            # Map event types to weights
            weight_map = {
                'impression': 0.0,
                'click': 0.5,
                'view': 0.5, 
                'save': 0.7,
                'apply': 1.0,
                'interview': 1.5,
                'offer': 2.0
            }
            df['weight'] = df['event_type'].map(weight_map)
            return df
        except FileNotFoundError:
            return self._generate_synthetic_interactions()
    
    def generate_training_pairs(self, n_negatives: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Generate positive and negative training pairs with labels."""
        internships = self.load_internships()
        profiles = self.load_profiles()
        interactions = self.load_interactions()
        
        # Get positive pairs (user, internship with positive interaction)
        positive_interactions = interactions[interactions['weight'] > 0]
        positive_pairs = []
        positive_labels = []
        
        for _, interaction in positive_interactions.iterrows():
            user_id = interaction['user_id']
            intern_id = interaction['internship_id']
            
            user_profile = profiles[profiles['user_id'] == user_id].iloc[0].to_dict()
            intern_data = internships[internships['internship_id'] == intern_id].iloc[0].to_dict()
            
            positive_pairs.append((user_profile, intern_data))
            positive_labels.append(interaction['weight'])
        
        # Generate negative pairs
        negative_pairs = []
        negative_labels = []
        
        for pos_pair, pos_label in zip(positive_pairs, positive_labels):
            user_profile = pos_pair[0]
            
            # Sample random internships not interacted with by this user
            user_interactions = interactions[interactions['user_id'] == user_profile['user_id']]
            user_intern_ids = set(user_interactions['internship_id'])
            
            available_internships = internships[~internships['internship_id'].isin(user_intern_ids)]
            
            if len(available_internships) > 0:
                negatives = available_internships.sample(min(n_negatives, len(available_internships)))
                for _, intern_row in negatives.iterrows():
                    negative_pairs.append((user_profile, intern_row.to_dict()))
                    negative_labels.append(0.0)
        
        # Combine and shuffle
        all_pairs = positive_pairs + negative_pairs
        all_labels = positive_labels + negative_labels
        
        return shuffle(np.array(all_pairs), np.array(all_labels), random_state=42)
    
    def _generate_synthetic_internships(self, n: int = 1000) -> pd.DataFrame:
        """Generate synthetic internships data for testing."""
        sectors = ["govtech", "agriculture", "healthcare", "education", "finance", "retail"]
        locations = ["Delhi", "Mumbai", "Bangalore", "Chennai", "Kolkata", "Hyderabad", "Pune"]
        skills_pool = ["python", "java", "sql", "machine learning", "data analysis", "web development", 
                      "mobile development", "cloud computing", "devops", "ui/ux design"]
        
        internships = []
        for i in range(n):
            n_skills = random.randint(2, 6)
            skills = random.sample(skills_pool, n_skills)
            
            internships.append({
                'internship_id': f"INT-{i:04d}",
                'title': f"Internship in {random.choice(sectors)}",
                'description': f"Description for internship {i}",
                'skills': ', '.join(skills),
                'sector': random.choice(sectors),
                'location': random.choice(locations),
                'location_lat': random.uniform(8.0, 37.0),
                'location_lon': random.uniform(68.0, 97.0),
                'remote_flag': random.choice([True, False]),
                'required_edu': random.choice(["high_school", "undergrad", "masters", "phd"]),
                'posted_at': datetime.datetime.now() - datetime.timedelta(days=random.randint(0, 30)),
                'deadline': datetime.datetime.now() + datetime.timedelta(days=random.randint(1, 60)),
                'popularity_score': random.uniform(0.0, 1.0)
            })
        
        return pd.DataFrame(internships)
    
    def _generate_synthetic_profiles(self, n: int = 200) -> pd.DataFrame:
        """Generate synthetic user profiles."""
        profiles = []
        for i in range(n):
            profiles.append({
                'user_id': f"USER-{i:04d}",
                'education': random.choice(["high_school", "undergrad", "masters", "phd"]),
                'skills': 'python, sql, data analysis',
                'sectors': 'govtech, agriculture, healthcare',
                'locations': 'Delhi, Mumbai, Bangalore',
                'device_lang': random.choice(["en", "hi", "ta", "te"]),
                'created_at': datetime.datetime.now() - datetime.timedelta(days=random.randint(0, 365))
            })
        return pd.DataFrame(profiles)
    
    def _generate_synthetic_interactions(self) -> pd.DataFrame:
        """Generate synthetic interaction data."""
        # This would normally load from real data
        return pd.DataFrame(columns=['user_id', 'internship_id', 'event_type', 'timestamp'])