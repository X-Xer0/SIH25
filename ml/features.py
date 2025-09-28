"""Feature preprocessing and builders for SaralIntern recommender."""
import re
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
from fuzzywuzzy import process
import joblib
import json
from geopy.distance import geodesic

class SkillCanonicalizer:
    """Maps raw skill tokens to canonical skill IDs using fuzzy matching."""
    
    def __init__(self, skill_taxonomy: Dict[str, List[str]]):
        self.skill_taxonomy = skill_taxonomy
        self.canonical_to_variants = {}
        self._build_mapping()
    
    def _build_mapping(self):
        """Build mapping from canonical skills to variants."""
        for canonical, variants in self.skill_taxonomy.items():
            self.canonical_to_variants[canonical] = variants + [canonical]
    
    def canonicalize_skill(self, raw_skill: str, threshold: int = 80) -> str:
        """Convert raw skill to canonical form using fuzzy matching."""
        raw_skill = raw_skill.lower().strip()
        
        # Exact match in variants
        for canonical, variants in self.canonical_to_variants.items():
            if raw_skill in [v.lower() for v in variants]:
                return canonical
        
        # Fuzzy match
        all_skills = list(self.canonical_to_variants.keys())
        match, score = process.extractOne(raw_skill, all_skills)
        return match if score >= threshold else raw_skill
    
    def canonicalize_skill_list(self, skills: List[str]) -> List[str]:
        """Canonicalize a list of skills."""
        return [self.canonicalize_skill(skill) for skill in skills if skill.strip()]

class FeatureBuilder:
    """Builds feature vectors for user-internship pairs."""
    
    def __init__(self, vectorizer: TfidfVectorizer, skill_canonicalizer: SkillCanonicalizer):
        self.vectorizer = vectorizer
        self.skill_canonicalizer = skill_canonicalizer
        self.scaler = MinMaxScaler()
        
    def build_feature_vector(self, user_profile: Dict, internship_row: Dict) -> np.ndarray:
        """
        Build feature vector for (user, internship) pair.
        Returns: [skill_sim, edu_match, interest_overlap, location_score, popularity_norm, deadline_norm]
        """
        features = []
        
        # 1. Skill similarity (0-1)
        skill_sim = self._compute_skill_similarity(user_profile, internship_row)
        features.append(skill_sim)
        
        # 2. Education match (0, 0.5, 1)
        edu_match = self._compute_education_match(user_profile, internship_row)
        features.append(edu_match)
        
        # 3. Interest overlap (0-1)
        interest_overlap = self._compute_interest_overlap(user_profile, internship_row)
        features.append(interest_overlap)
        
        # 4. Location score (0-1)
        location_score = self._compute_location_score(user_profile, internship_row)
        features.append(location_score)
        
        # 5. Popularity normalized (0-1)
        popularity_norm = internship_row.get('popularity_score', 0.5)
        features.append(popularity_norm)
        
        # 6. Time to deadline normalized (0-1, higher = more urgent)
        deadline_norm = self._compute_deadline_score(internship_row)
        features.append(deadline_norm)
        
        return np.array(features, dtype=np.float32)
    
    def _compute_skill_similarity(self, user_profile: Dict, internship_row: Dict) -> float:
        """Compute cosine similarity between user skills and internship skills."""
        user_skills = self.skill_canonicalizer.canonicalize_skill_list(
            user_profile.get('skills', [])
        )
        internship_skills = self.skill_canonicalizer.canonicalize_skill_list(
            internship_row.get('skills', [])
        )
        
        if not user_skills or not internship_skills:
            return 0.0
        
        # Create TF-IDF vectors for skill sets
        user_text = ' '.join(user_skills)
        intern_text = ' '.join(internship_skills)
        
        try:
            user_vec = self.vectorizer.transform([user_text])
            intern_vec = self.vectorizer.transform([intern_text])
            similarity = cosine_similarity(user_vec, intern_vec)[0][0]
            return float(similarity)
        except:
            return 0.0
    
    def _compute_education_match(self, user_profile: Dict, internship_row: Dict) -> float:
        """Compute education compatibility score."""
        edu_levels = {"high_school": 0, "undergrad": 1, "masters": 2, "phd": 3}
        user_edu = user_profile.get('education', 'undergrad')
        required_edu = internship_row.get('required_edu', 'undergrad')
        
        user_level = edu_levels.get(user_edu, 1)
        req_level = edu_levels.get(required_edu, 1)
        
        if user_level >= req_level:
            return 1.0  # Exact or overqualified
        elif user_level == req_level - 1:
            return 0.5  # One level below
        else:
            return 0.0  # Underqualified
    
    def _compute_interest_overlap(self, user_profile: Dict, internship_row: Dict) -> float:
        """Compute sector interest overlap."""
        user_sectors = set(s.strip().lower() for s in user_profile.get('sectors', []))
        intern_sector = internship_row.get('sector', '').lower().strip()
        
        if not user_sectors or not intern_sector:
            return 0.0
        
        overlap = 1.0 if intern_sector in user_sectors else 0.0
        return overlap
    
    def _compute_location_score(self, user_profile: Dict, internship_row: Dict) -> float:
        """Compute location compatibility score."""
        # Remote work always matches
        if internship_row.get('remote_flag', False):
            return 1.0
        
        user_locations = [loc.strip().lower() for loc in user_profile.get('locations', [])]
        intern_location = internship_row.get('location', '').lower().strip()
        
        # Exact location match
        if intern_location in user_locations:
            return 1.0
        
        # Coordinate-based distance (if available)
        user_coords = user_profile.get('preferred_coords')
        intern_lat = internship_row.get('location_lat')
        intern_lon = internship_row.get('location_lon')
        
        if user_coords and intern_lat and intern_lon:
            try:
                distance_km = geodesic(user_coords, (intern_lat, intern_lon)).km
                if distance_km < 50:  # Within 50km
                    return 0.7
                elif distance_km < 200:  # Within 200km  
                    return 0.3
            except:
                pass
        
        return 0.0
    
    def _compute_deadline_score(self, internship_row: Dict) -> float:
        """Compute normalized urgency score based on deadline."""
        import datetime
        deadline = internship_row.get('deadline')
        if not deadline:
            return 0.5
        
        if isinstance(deadline, str):
            deadline = datetime.datetime.fromisoformat(deadline.replace('Z', '+00:00'))
        
        days_left = (deadline - datetime.datetime.now().astimezone()).days
        # Normalize: 30+ days = 0.1, 1 day = 1.0
        return max(0.1, min(1.0, 1.0 - (days_left / 30.0)))