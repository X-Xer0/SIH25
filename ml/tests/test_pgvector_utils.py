"""Unit tests for pgvector utilities."""
import pytest
import numpy as np
from pgvector_utils import FallbackVectorSearch

def test_fallback_vector_search():
    """Test fallback vector search implementation."""
    search = FallbackVectorSearch()
    
    # Create sample vectors
    vectors = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], 
        [0.0, 0.0, 1.0]
    ])
    ids = ["int1", "int2", "int3"]
    
    search.build_index(vectors, ids)
    
    # Query similar to first vector
    query = np.array([0.9, 0.1, 0.0])
    results = search.query_similar(query, top_n=2)
    
    assert len(results) == 2
    assert "int1" in results  # Should be most similar

def test_fallback_empty_query():
    """Test fallback search with empty query."""
    search = FallbackVectorSearch()
    
    with pytest.raises(RuntimeError):
        search.query_similar(np.array([1.0, 0.0]))

if __name__ == '__main__':
    pytest.main([__file__])