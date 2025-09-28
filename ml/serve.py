"""FastAPI server for internship recommendations."""
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
import tensorflow as tf
import json
import redis
import asyncpg
from typing import List, Dict, Any, Optional
import yaml
import os

from features import FeatureBuilder, SkillCanonicalizer
from retrieval import CandidateRetriever
from pgvector_utils import PGVectorClient

# Load config
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

app = FastAPI(title="SaralIntern ML Service", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global components
skill_canonicalizer = None
feature_builder = None
retriever = None
tflite_interpreter = None
redis_client = None
pg_client = None

class RecommendationRequest:
    user_id: Optional[str] = None
    profile: Dict[str, Any]
    top_k: int = 5

class RecommendationResponse:
    user_id: str
    recommendations: List[Dict[str, Any]]

async def init_components():
    """Initialize ML components on startup."""
    global skill_canonicalizer, feature_builder, retriever, tflite_interpreter, redis_client, pg_client
    
    print("Initializing ML components...")
    
    # Load skill taxonomy
    skill_taxonomy = load_skill_taxonomy()
    skill_canonicalizer = SkillCanonicalizer(skill_taxonomy)
    
    # Load vectorizer
    try:
        import joblib
        vectorizer = joblib.load(config['model']['vectorizer_path'])
    except:
        print("Vectorizer not found, initializing empty")
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(max_features=2000)
    
    feature_builder = FeatureBuilder(vectorizer, skill_canonicalizer)
    
    # Initialize Redis
    try:
        redis_client = redis.Redis(
            host=config['redis']['host'],
            port=config['redis']['port'],
            decode_responses=True
        )
        redis_client.ping()
        print("Redis connected successfully")
    except:
        print("Redis connection failed, using in-memory cache")
        redis_client = None
    
    # Initialize PostgreSQL with pgvector
    try:
        pg_client = PGVectorClient(
            host=config['database']['host'],
            port=config['database']['port'],
            database=config['database']['name'],
            user=config['database']['user'],
            password=config['database']['password']
        )
        await pg_client.connect()
        print("PostgreSQL with pgvector connected successfully")
    except Exception as e:
        print(f"PostgreSQL connection failed: {e}")
        pg_client = None
    
    # Initialize retriever
    retriever = CandidateRetriever(vectorizer, pg_client)
    
    # Load TFLite model
    try:
        tflite_interpreter = tf.lite.Interpreter(
            model_path=config['model']['student_model_path']
        )
        tflite_interpreter.allocate_tensors()
        print("TFLite model loaded successfully")
    except Exception as e:
        print(f"TFLite model loading failed: {e}")
        tflite_interpreter = None
    
    print("All components initialized successfully")

def load_skill_taxonomy() -> Dict[str, List[str]]:
    """Load skill taxonomy from file or return default."""
    try:
        with open(config['model']['skill_taxonomy_path'], 'r') as f:
            return json.load(f)
    except:
        # Return minimal taxonomy
        return {
            "python": ["python", "python3"],
            "machine learning": ["ml", "machine learning"],
            "data analysis": ["data analytics", "data analysis"],
            "sql": ["sql", "mysql", "database"]
        }

def infer_tflite(features: np.ndarray) -> np.ndarray:
    """Run inference using TFLite interpreter."""
    if tflite_interpreter is None:
        raise RuntimeError("TFLite interpreter not initialized")
    
    input_details = tflite_interpreter.get_input_details()
    output_details = tflite_interpreter.get_output_details()
    
    # Ensure input shape matches
    expected_shape = input_details[0]['shape']
    if features.shape != tuple(expected_shape):
        features = features.reshape(expected_shape)
    
    # Set input and run
    tflite_interpreter.set_tensor(input_details[0]['index'], features.astype(np.float32))
    tflite_interpreter.invoke()
    
    # Get output
    output = tflite_interpreter.get_tensor(output_details[0]['index'])
    return output.flatten()

def generate_explanation(internship: Dict, score: float, matched_skills: List[str]) -> str:
    """Generate human-readable explanation for recommendation."""
    reasons = []
    
    if score > 0.8:
        reasons.append("excellent match")
    elif score > 0.6:
        reasons.append("strong match")
    else:
        reasons.append("good potential match")
    
    if matched_skills:
        reasons.append(f"skills: {', '.join(matched_skills[:2])}")
    
    if internship.get('remote_flag'):
        reasons.append("remote opportunity")
    
    location = internship.get('location', '')
    if location:
        reasons.append(f"location: {location}")
    
    return " + ".join(reasons)

@app.on_event("startup")
async def startup_event():
    await init_components()

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "components": {
            "redis": redis_client is not None,
            "postgresql": pg_client is not None,
            "tflite_model": tflite_interpreter is not None
        }
    }

@app.post("/recommend", response_model=RecommendationResponse)
async def recommend_internships(request: Dict):
    """
    Get internship recommendations for a user profile.
    
    Request format:
    {
        "user_id": "optional-user-id",
        "profile": {
            "education": "B.Tech CSE",
            "skills": ["python", "nlp", "sql"],
            "sectors": ["govtech", "agriculture"],
            "locations": ["Bhopal", "Indore"],
            "experience_level": "undergrad",
            "device_lang": "hi"
        },
        "top_k": 5
    }
    """
    try:
        user_id = request.get('user_id', 'anonymous')
        profile = request['profile']
        top_k = request.get('top_k', 5)
        
        # Check cache first
        cache_key = f"recommend:{user_id}"
        if redis_client:
            cached = redis_client.get(cache_key)
            if cached:
                print(f"Returning cached recommendations for {user_id}")
                return json.loads(cached)
        
        # Step 1: Retrieve candidates
        candidates = await retriever.retrieve_candidates(profile, top_n=50)
        
        if not candidates:
            raise HTTPException(404, "No suitable internships found")
        
        # Step 2: Score candidates with neural model
        scored_candidates = []
        for candidate in candidates:
            # Build feature vector
            features = feature_builder.build_feature_vector(profile, candidate)
            
            # Score with TFLite model
            score = infer_tflite(features.reshape(1, -1))[0]
            
            # Find matched skills
            user_skills = set(skill_canonicalizer.canonicalize_skill_list(
                profile.get('skills', [])
            ))
            intern_skills = set(skill_canonicalizer.canonicalize_skill_list(
                candidate.get('skills', [])
            ))
            matched_skills = list(user_skills.intersection(intern_skills))[:3]
            
            # Apply rule-based boosts
            if matched_skills:
                score = min(1.0, score + 0.1)  # Small boost for skill matches
            
            if candidate.get('remote_flag') and 'remote' in profile.get('locations', []):
                score = min(1.0, score + 0.05)  # Small boost for remote preference
            
            scored_candidates.append({
                'internship_id': candidate['internship_id'],
                'title': candidate['title'],
                'score': float(score),
                'matched_skills': matched_skills,
                'reason': generate_explanation(candidate, score, matched_skills),
                'location': candidate.get('location'),
                'remote_flag': candidate.get('remote_flag', False),
                'sector': candidate.get('sector')
            })
        
        # Step 3: Sort and take top K
        scored_candidates.sort(key=lambda x: x['score'], reverse=True)
        top_recommendations = scored_candidates[:top_k]
        
        response = {
            'user_id': user_id,
            'recommendations': top_recommendations
        }
        
        # Cache results
        if redis_client:
            redis_client.setex(
                cache_key,
                config['serving']['cache_ttl_hours'] * 3600,
                json.dumps(response)
            )
        
        return response
        
    except Exception as e:
        raise HTTPException(500, f"Recommendation failed: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(
        app,
        host=config['serving']['host'],
        port=config['serving']['port']
    )