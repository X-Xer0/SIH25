"""PostgreSQL pgvector utilities for similarity search."""
import asyncpg
import numpy as np
from typing import List, Optional

class PGVectorClient:
    """Client for pgvector operations."""
    
    def __init__(self, host: str, port: int, database: str, user: str, password: str):
        self.host = host
        self.port = port
        self.database = database
        self.user = user
        self.password = password
        self.connection = None
    
    async def connect(self):
        """Establish database connection."""
        self.connection = await asyncpg.connect(
            host=self.host,
            port=self.port,
            database=self.database,
            user=self.user,
            password=self.password
        )
        
        # Enable pgvector extension
        await self.connection.execute('CREATE EXTENSION IF NOT EXISTS vector')
    
    async def create_internship_table(self):
        """Create internships table with vector column if not exists."""
        await self.connection.execute('''
            CREATE TABLE IF NOT EXISTS internships (
                internship_id TEXT PRIMARY KEY,
                title TEXT,
                description TEXT,
                skills TEXT,
                sector TEXT,
                location TEXT,
                location_lat FLOAT,
                location_lon FLOAT,
                remote_flag BOOLEAN,
                required_edu TEXT,
                posted_at TIMESTAMP,
                deadline TIMESTAMP,
                popularity_score FLOAT,
                embedding VECTOR(2000)
            )
        ''')
        
        # Create index for similarity search
        await self.connection.execute('''
            CREATE INDEX IF NOT EXISTS internship_embedding_idx 
            ON internships USING ivfflat (embedding vector_cosine_ops)
        ''')
    
    async def upsert_internship_vector(self, internship_id: str, vector: np.ndarray):
        """Insert or update internship with vector embedding."""
        vector_list = vector.tolist() if hasattr(vector, 'tolist') else vector
        
        await self.connection.execute('''
            INSERT INTO internships (internship_id, embedding)
            VALUES ($1, $2)
            ON CONFLICT (internship_id) 
            DO UPDATE SET embedding = $2
        ''', internship_id, vector_list)
    
    async def query_similar_internships(self, query_vector: np.ndarray, 
                                      top_n: int = 50) -> List[str]:
        """Find similar internships using cosine similarity."""
        if self.connection is None:
            raise RuntimeError("Database connection not established")
        
        query_vec = query_vector.flatten().tolist()
        
        rows = await self.connection.fetch('''
            SELECT internship_id 
            FROM internships 
            ORDER BY embedding <=> $1
            LIMIT $2
        ''', query_vec, top_n)
        
        return [row['internship_id'] for row in rows]
    
    async def close(self):
        """Close database connection."""
        if self.connection:
            await self.connection.close()

# Fallback implementation using scikit-learn
from sklearn.neighbors import NearestNeighbors

class FallbackVectorSearch:
    """Fallback vector search using scikit-learn for local development."""
    
    def __init__(self):
        self.vectors = None
        self.internship_ids = None
        self.nn_index = None
    
    def build_index(self, vectors: np.ndarray, internship_ids: List[str]):
        """Build NearestNeighbors index."""
        self.vectors = vectors
        self.internship_ids = internship_ids
        self.nn_index = NearestNeighbors(n_neighbors=50, metric='cosine')
        self.nn_index.fit(vectors)
    
    def query_similar(self, query_vector: np.ndarray, top_n: int = 50) -> List[str]:
        """Query similar internships."""
        if self.nn_index is None:
            raise RuntimeError("Index not built")
        
        distances, indices = self.nn_index.kneighbors(
            query_vector.reshape(1, -1), n_neighbors=top_n
        )
        
        return [self.internship_ids[i] for i in indices[0]]