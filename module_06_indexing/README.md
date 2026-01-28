# Module 6: Indexing Fundamentals

## Learning Objectives

- Understand why indexing matters (O(n) vs O(log n))
- Master different index types (FLAT, HNSW, IVF)
- Benchmark search performance
- Tune index parameters
- Make informed index selection decisions

## Prerequisites

- Modules 4-5 complete
- Understanding of embeddings and similarity

---

## Why Indexing?

```mermaid
flowchart TB
    subgraph "Without Index (Brute Force)"
        Q1["Query Vector"] --> Compare1["Compare with<br/>ALL vectors"]
        Compare1 --> Calc1["1M comparisons<br/>O(n)"]
        Calc1 --> R1["100% Recall<br/>SLOW"]
    end
    
    subgraph "With Index (e.g., HNSW)"
        Q2["Query Vector"] --> Nav["Navigate Index<br/>Graph"]
        Nav --> Calc2["~1000 comparisons<br/>O(log n)"]
        Calc2 --> R2["99% Recall<br/>FAST"]
    end
    
    style R1 fill:#ffccbc
    style R2 fill:#c8e6c9
```

**Without Index (Brute Force):**
- Search ALL vectors: O(n) complexity
- 1M vectors = 1M distance calculations
- Slow but 100% accurate

**With Index:**
- Search subset: O(log n) complexity
- 1M vectors = ~1000 calculations (graph index)
- Fast but may miss some results (recall <100%)

### Trade-off

```
Indexing = Speed vs Accuracy trade-off

FLAT:  100% recall, slow
HNSW:  >99% recall, very fast
IVF:   95-99% recall, fast
```

---

## Index Types

### FLAT (Baseline)

**How it works:** Brute force search (no actual index)

**Characteristics:**
- Searches all vectors
- 100% recall (exact search)
- No build time
- Slow for large datasets

**When to use:**
- Small datasets (<10K vectors)
- Need perfect recall
- Benchmarking baseline

**Milvus Lite:** Supports FLAT

```python
index_params = {
    "metric_type": "COSINE",
    "index_type": "FLAT",
    "params": {}
}
```

---

### HNSW (Hierarchical Navigable Small World)

**How it works:** Multi-layer graph structure

**Characteristics:**
- Very fast search
- >99% recall with tuning
- Higher memory usage
- Moderate build time

**Parameters:**
- `M`: Connections per node (16-64)
- `efConstruction`: Build quality (100-500)

**When to use:**
- Need high recall AND speed
- Have sufficient memory
- Production systems

**Milvus Lite:** Supports HNSW

```python
index_params = {
    "metric_type": "COSINE",
    "index_type": "HNSW",
    "params": {"M": 16, "efConstruction": 200}
}

# Search params
search_params = {"ef": 100}
```

---

### IVF_FLAT (Inverted File)

**How it works:** 
1. Cluster vectors into partitions
2. Search only relevant partitions

**Characteristics:**
- Fast search
- 95-99% recall
- Lower memory than HNSW
- Moderate build time

**Parameters:**
- `nlist`: Number of clusters (16-16384)
- `nprobe`: Partitions to search (1-nlist)

**When to use:**
- Large datasets (>100K)
- Balance speed/recall
- Memory constrained

**Milvus Lite:** NOT supported (use FLAT or HNSW)

```python
# Full Milvus only
index_params = {
    "metric_type": "COSINE",
    "index_type": "IVF_FLAT",
    "params": {"nlist": 128}
}

search_params = {"nprobe": 10}
```

---

### AUTOINDEX

**How it works:** Milvus automatically selects index type

**When to use:**
- Unsure which index to choose
- Want simplicity
- Trust Milvus optimization

**Milvus Lite:** Supports AUTOINDEX

```python
index_params = {
    "metric_type": "COSINE",
    "index_type": "AUTOINDEX",
    "params": {}
}
```

---

## Index Selection Guide

```mermaid
flowchart TD
    Start["Choose Index Type"] --> Size{"Dataset Size?"}
    
    Size -->|"<10K"| FLAT["FLAT<br/>100% recall<br/>Simple"]
    Size -->|"10K-100K"| Memory{"High Memory?"}
    Size -->|">100K"| Memory2{"High Memory?"}
    Size -->|"Unsure"| AUTO["AUTOINDEX<br/>Let Milvus decide"]
    
    Memory -->|Yes| HNSW1["HNSW<br/>>99% recall<br/>Very fast"]
    Memory -->|No| IVF1["IVF_FLAT<br/>95-99% recall<br/>Medium speed"]
    
    Memory2 -->|Yes| HNSW2["HNSW<br/>Best choice<br/>Scalable"]
    Memory2 -->|No| IVF2["IVF_PQ<br/>Compressed<br/>Large scale"]
    
    style HNSW1 fill:#c8e6c9
    style HNSW2 fill:#c8e6c9
    style FLAT fill:#bbdefb
    style AUTO fill:#fff9c4
```

| Dataset Size | Memory | Speed Need | Recommended |
|--------------|--------|------------|-------------|
| <10K | Any | Any | FLAT |
| 10K-100K | High | Fast | HNSW |
| 10K-100K | Low | Medium | IVF_FLAT |
| >100K | High | Very Fast | HNSW |
| >100K | Low | Fast | IVF_SQ8 |
| >1M | Any | Fastest | IVF_PQ |
| Unsure | Any | Any | AUTOINDEX |

---

## Parameter Tuning

### HNSW Parameters

**M (connections per node):**
- Higher = Better recall, more memory
- Recommended: 16-32 (general), 48-64 (high quality)

**efConstruction (build effort):**
- Higher = Better index quality, slower build
- Recommended: 200-500

**ef (search effort):**
- Higher = Better recall, slower search
- Recommended: Start with 100, tune based on recall

### IVF Parameters

**nlist (cluster count):**
- Rule of thumb: `sqrt(num_vectors)`
- 100K vectors → nlist=316
- 1M vectors → nlist=1000

**nprobe (search clusters):**
- Higher = Better recall, slower
- Recommended: 10-20 for 95%+ recall

---

## Performance Metrics

### Recall

```
Recall = Found Relevant / Total Relevant

100% = Perfect (found all similar vectors)
95% = Good (missed 5%)
90% = Acceptable for some use cases
<90% = Too low for most applications
```

### QPS (Queries Per Second)

```
Higher = Better performance

FLAT: 10-100 QPS (small datasets)
HNSW: 1000-10000 QPS
IVF: 500-5000 QPS
```

### Memory Usage

```
FLAT: vectors × dimension × 4 bytes
HNSW: 1.5-2x FLAT size
IVF: 1.1-1.3x FLAT size
```

---

## Performance Comparison Visualization

```mermaid
graph TB
    subgraph "Index Performance Matrix"
        A["FLAT"] ---|"Recall: 100%<br/>Speed: Slow"| R1["Small Datasets"]
        B["HNSW"] ---|"Recall: 99%<br/>Speed: Very Fast"| R2["Production Default"]
        C["IVF_FLAT"] ---|"Recall: 95-99%<br/>Speed: Fast"| R3["Medium Datasets"]
        D["AUTOINDEX"] ---|"Recall: Varies<br/>Speed: Auto-tuned"| R4["When Unsure"]
    end
    
    style B fill:#c8e6c9
    style A fill:#bbdefb
    style C fill:#fff9c4
    style D fill:#ffe0b2
```

## Build Time

| Index | 100K vectors | 1M vectors |
|-------|-------------|------------|
| FLAT | Instant | Instant |
| HNSW | ~1 min | ~15 min |
| IVF | ~30 sec | ~5 min |

---

## Benchmarking Strategy

### 1. Establish Baseline

```python
# Start with FLAT
index_params = {"metric_type": "COSINE", "index_type": "FLAT"}

# Measure:
# - Search time
# - Recall (100% baseline)
```

### 2. Test HNSW

```python
# Try HNSW
index_params = {"index_type": "HNSW", "params": {"M": 16, "efConstruction": 200}}

# Tune ef: 50, 100, 200
search_params = {"ef": 100}

# Measure recall vs FLAT
```

### 3. Compare

```
Index   | Time | Recall | Memory
--------|------|--------|-------
FLAT    | 100ms| 100%   | 1.0x
HNSW(50)| 5ms  | 95%    | 1.5x
HNSW(100)| 8ms | 98%    | 1.5x
HNSW(200)| 12ms| 99%+   | 1.5x
```

---

## Production Best Practices

### 1. Index Selection

- Start with AUTOINDEX or HNSW
- Benchmark on representative data
- Monitor recall in production

### 2. Parameter Tuning

- Begin with defaults
- Tune based on requirements:
  - Need speed → Lower ef/nprobe
  - Need recall → Higher ef/nprobe

### 3. Monitoring

Track:
- Search latency (p50, p95, p99)
- Recall (sample queries)
- Memory usage
- Index build time

### 4. Re-indexing

- As data grows, re-evaluate index type
- Schedule rebuilds during low traffic
- A/B test new index configurations

---

## Common Pitfalls

### 1. Wrong Index for Dataset Size

```python
# 10M vectors with FLAT → Very slow!
# 1K vectors with complex index → Overkill
```

### 2. Not Tuning Parameters

```python
# Using default ef=50 when you need >95% recall
# Should increase to 100-200
```

### 3. Ignoring Recall

```python
# Fast search but 80% recall
# → Missing 20% of relevant results!
```

---

## Hands-On Exercises

### Exercise 1: Benchmark FLAT vs HNSW

Create collection with 10K vectors:
- Index with FLAT
- Index with HNSW
- Compare search time

### Exercise 2: Tune HNSW

Test different `ef` values (50, 100, 200):
- Measure recall
- Measure latency
- Find optimal balance

### Exercise 3: Memory Analysis

Calculate memory for:
- 100K vectors, 384 dims
- FLAT, HNSW, IVF
- Choose based on budget

---

## Key Takeaways

✅ **FLAT:** Small datasets, perfect recall  
✅ **HNSW:** Production default, high recall + speed  
✅ **IVF:** Large datasets, memory constrained  
✅ **AUTOINDEX:** When unsure  
✅ **Always benchmark** on your data  
✅ **Monitor recall** in production  

---

## Next Module

**Module 7:** Search Parameters & Tuning - Consistency levels, time travel

---

## Resources

- [Milvus Index Types](https://milvus.io/docs/index.md)
- [HNSW Paper](https://arxiv.org/abs/1603.09320)
- [Index Benchmarks](https://milvus.io/docs/benchmark.md)
