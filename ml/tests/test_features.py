"""Unit tests for feature preprocessing."""
import pytest
import numpy as np
from features import SkillCanonicalizer, FeatureBuilder
from sklearn.feature_extraction.text import TfidfVectorizer

def test_skill_canonicalizer():
    """Test skill canonicalization with fuzzy matching."""
    taxonomy = {
        "python": ["python", "python3", "py"],
        "machine learning": ["ml", "machine learning"]
    }
    canonicalizer = SkillCanonicalizer(taxonomy)
    
    assert canonicalizer.canonicalize_skill("python") == "python"
    assert canonicalizer.canonicalize_skill("py") == "python"
    assert canonicalizer.canonicalize_skill("ml") == "machine learning"
    assert canonicalizer.canonicalize_skill("unknown") == "unknown"

def test_feature_builder_education_match():
    """Test education matching logic."""
    vectorizer = TfidfVectorizer(max_features=100)
    vectorizer.fit(["python sql data analysis"])
    
    canonicalizer = SkillCanonicalizer({})
    builder = FeatureBuilder(vectorizer, canonicalizer)
    
    user_profile = {"education": "masters"}
    internship = {"required_edu": "undergrad"}
    
    features = builder.build_feature_vector(user_profile, internship)
    assert features[1] == 1.0  # masters >= undergrad
    
    user_profile = {"education": "high_school"}
    internship = {"required_edu": "masters"}
    features = builder.build_feature_vector(user_profile, internship)
    assert features[1] == 0.0  # high_school < masters

def test_feature_builder_remote_location():
    """Test location scoring with remote work."""
    vectorizer = TfidfVectorizer(max_features=100)
    vectorizer.fit(["test skills"])
    
    canonicalizer = SkillCanonicalizer({})
    builder = FeatureBuilder(vectorizer, canonicalizer)
    
    user_profile = {"locations": ["Delhi"]}
    internship = {"remote_flag": True, "location": "Mumbai"}
    
    features = builder.build_feature_vector(user_profile, internship)
    assert features[3] == 1.0  # Remote always matches

if __name__ == '__main__':
    pytest.main([__file__])