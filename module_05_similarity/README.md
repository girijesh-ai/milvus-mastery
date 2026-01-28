# Module 5: Similarity Metrics & Search

## Learning Objectives

- Understand distance vs similarity concepts
- Master COSINE, L2, IP, and Hamming metrics
- Choose the right metric for your data type
- Implement metric comparison experiments
- Understand normalization strategies

## Prerequisites

- Module 4 (Embeddings) complete
- Understanding of vectors and dot products

---

## Distance vs Similarity

**Distance:** How far apart two vectors are (lower = more similar)  
**Similarity:** How close two vectors are (higher = more similar)

```mermaid
graph TB
    Metrics["Similarity Metrics"]
    
    Metrics --> Distance["Distance Metrics<br/>(lower = more similar)"]
    Metrics --> Similarity["Similarity Metrics<br/>(higher = more similar)"]
    
    Distance --> L2["L2 / Euclidean<br/>Range: [0, ∞)"]
    Distance --> Hamming["Hamming<br/>Range: [0, dim]"]
    
    Similarity --> COSINE["COSINE<br/>Range: [-1, 1]"]
    Similarity --> IP["Inner Product<br/>Range: (-∞, ∞)"]
    
    style L2 fill:#ffccbc
    style COSINE fill:#c8e6c9
    style IP fill:#c8e6c9
```

```
Distance metrics: L2, Hamming
Similarity metrics: COSINE, Inner Product (IP)
```

---

## Metric Deep Dive

### COSINE Similarity

**Formula:** `cos(θ) = (A · B) / (||A|| × ||B||)`

**Range:** [-1, 1] (Milvus inverts to distance: [0, 2])  
**Best for:** Text embeddings, direction matters

**When to use:**
- Text search (sentence-transformers)
- When vector magnitude varies
- Direction is more important than magnitude

**Example:**
```
vec1 = [1, 0, 0]
vec2 = [2, 0, 0]  # Same direction, different magnitude
COSINE similarity = 1.0 (identical direction!)
```

---

### L2 (Euclidean) Distance

**Formula:** `L2 = √Σ(Ai - Bi)²`

**Range:** [0, ∞) (lower = more similar)  
**Best for:** Image embeddings, spatial data

**When to use:**
- Image similarity
- When absolute position matters
- Geometric/spatial data

**Example:**
```
point1 = [0, 0]
point2 = [3, 4]
L2 distance = √(3² + 4²) = 5
```

---

### IP (Inner Product)

**Formula:** `IP = A · B = Σ(Ai × Bi)`

**Range:** (-∞, ∞) (higher = more similar)  
**Best for:** Normalized vectors, recommendations

**When to use:**
- Vectors are pre-normalized
- Slightly faster than COSINE
- Recommendation systems

**Relationship with COSINE:**
```
If vectors are normalized (||A|| = ||B|| = 1):
IP = COSINE
```

---

### Hamming Distance

**Formula:** Count of differing bits

**Range:** [0, dimension] (lower = more similar)  
**Best for:** Binary vectors

**When to use:**
- Binary embeddings (SimHash, LSH)
- Extreme efficiency needed
- 32x smaller than float vectors

---

## Metric Selection Guide

```mermaid
flowchart TD
    Start["Choose Similarity Metric"] --> DataType{"Data Type?"}
    
    DataType -->|Text| TextQ{"Vectors<br/>Normalized?"}
    DataType -->|Images| L2["Use L2<br/>(Spatial distance)"]
    DataType -->|Binary| Hamming["Use Hamming<br/>(Bit differences)"]
    
    TextQ -->|Yes| IP["Use IP<br/>(Faster)"]
    TextQ -->|No| COSINE["Use COSINE<br/>(Standard)"]
    
    style COSINE fill:#c8e6c9
    style L2 fill:#bbdefb
    style IP fill:#c8e6c9
    style Hamming fill:#fff9c4
```

| Data Type | Recommended Metric | Why |
|-----------|-------------------|-----|
| Text (semantic) | COSINE | Handles varying lengths well |
| Images | L2 | Spatial relationships matter |
| Audio | COSINE or L2 | Depends on feature extraction |
| Normalized vectors | IP | Faster, equivalent to COSINE |
| Binary vectors | Hamming | Only option for binary |
| Recommendations | IP | Dot product = preference score |

---

## Normalization

### Why Normalize?

Makes IP equivalent to COSINE (faster computation)

```python
import numpy as np

def normalize(embeddings):
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

# After normalization: IP ≈ COSINE
```

### When to Normalize

- ✅ Using IP metric
- ✅ Want consistent similarity scores
- ✅ Combining embeddings from different sources
- ❌ Using L2 (defeats the purpose)

---

## Comparison Example

```mermaid
graph LR
    subgraph "Same Vectors, Different Metrics"
        A["vec_a = [1, 2, 3]"] 
        B["vec_b = [2, 4, 6]<br/>(2x vec_a)"]
    end
    
    A --> C["COSINE: 1.0<br/>(same direction)"]
    A --> D["L2: 3.74<br/>(different positions)"]
    A --> E["IP: 28<br/>(magnitude matters)"]
    
    B --> C
    B --> D
    B --> E
    
    style C fill:#c8e6c9
    style D fill:#ffccbc
    style E fill:#fff9c4
```

Same vectors, different metrics:

```
vec_a = [1, 2, 3]
vec_b = [2, 4, 6]  # 2x vec_a

COSINE: 1.0 (identical direction)
L2: 3.74 (different positions)
IP: 28 (depends on magnitude)
```

**Insight:** COSINE ignores magnitude, L2 doesn't!

---

## Production Considerations

### Consistency

Always use the SAME metric for:
- Index creation
- Search queries
- Result ranking

### Performance

Speed ranking (fastest to slowest):
1. Hamming (binary)
2. IP (no norm needed)
3. COSINE (requires normalization)
4. L2 (square root calculation)

### Accuracy

Quality ranking (best to worst):
1. L2 (exact geometric distance)
2. COSINE (semantic similarity)
3. IP (if normalized)
4. Hamming (approximate)

---

## Common Pitfalls

### 1. Metric Mismatch

```python
# Index with COSINE
index_params = {"metric_type": "COSINE", ...}

# Search with L2 (WRONG!)
search_params = {"metric_type": "L2", ...}

# Result: Meaningless scores!
```

### 2. Unnormalized IP

```python
# IP assumes normalized vectors
# If not normalized: scores are inconsistent
```

### 3. COSINE for Spatial Data

```python
# L2 better for images/coordinates
# COSINE ignores spatial relationships
```

---

## Hands-On Exercises

### Exercise 1: Compare Metrics

Generate sample vectors and calculate:
- COSINE similarity
- L2 distance
- IP similarity

Observe how results differ.

### Exercise 2: Normalization Impact

Compare IP on:
- Non-normalized embeddings
- Normalized embeddings

See how normalization affects scores.

### Exercise 3: Real-World Selection

For these scenarios, choose the metric:
1. Semantic document search → ?
2. Face recognition → ?
3. Product recommendations → ?

---

## Key Takeaways

✅ **COSINE** for text (semantic search)  
✅ **L2** for images (spatial similarity)  
✅ **IP** for normalized vectors (efficiency)  
✅ **Hamming** for binary (extreme scale)  
✅ Always use **same metric** throughout  

---

## Next Module

**Module 6:** Indexing - Fast search at scale with FLAT, HNSW, IVF

---

## Resources

- [Milvus Distance Metrics](https://milvus.io/docs/metric.md)
- [Understanding Cosine Similarity](https://www.machinelearningplus.com/nlp/cosine-similarity/)
- [When to use which metric](https://weaviate.io/blog/distance-metrics-in-vector-search)
