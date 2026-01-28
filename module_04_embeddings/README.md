# Module 4: Embeddings & Vectorization

## Learning Objectives

By the end of this module, you will:
- Understand what embeddings are and why they matter
- Use different embedding models (sentence-transformers, custom)
- Generate embeddings for text, and understand multi-modal concepts
- Implement batch processing for efficiency
- Apply caching strategies for production
- Choose the right embedding model for your use case

## Prerequisites

- Completed Modules 1-3
- sentence-transformers installed
- Basic understanding of vectors and similarity

---

## What Are Embeddings?

**Embeddings** are dense vector representations of data (text, images, audio) in a continuous space where semantic similarity corresponds to spatial proximity.

### Conceptual Diagram

```mermaid
graph LR
    A["Text: 'cat'"] --> B["Embedding Model"]
    C["Text: 'kitten'"] --> B
    D["Text: 'car'"] --> B
    
    B --> E["Vector: [0.23, 0.89, ...]"] 
    B --> F["Vector: [0.25, 0.87, ...]"]    
    B --> G["Vector: [0.91, 0.12, ...]"]
    
    E -."similar".-> F
    E -."different".-> G
    
    style E fill:#c8e6c9
    style F fill:#c8e6c9
    style G fill:#ffccbc
```

### Simple Example

```
Text: "cat"     → Vector: [0.23, 0.89, 0.12, ..., 0.45]  (384 dimensions)
Text: "kitten" → Vector: [0.25, 0.87, 0.14, ..., 0.43]  (384 dimensions)
Text: "car"    → Vector: [0.91, 0.12, 0.78, ..., 0.09]  (384 dimensions)
```

Notice: "cat" and "kitten" have similar vectors (semantically related)  
But "car" has a very different vector (unrelated concept)

### Why Embeddings Matter

```mermaid
flowchart TB
    subgraph "Traditional Keyword Search"
        Q1["Query: 'automobile'"] --> Match1{"Exact Match?"}
        Match1 -->|Yes| R1["Found: 'automobile'"]
        Match1 -->|No| R2["Missed: 'car', 'vehicle'"]
    end
    
    subgraph "Embedding-Based Search"
        Q2["Query: 'automobile'"] --> Embed["Generate Embedding"]
        Embed --> Similar["Find Similar Vectors"]
        Similar --> R3["Found: 'car', 'vehicle',<br/>'sedan', 'auto'"]
    end
    
    style R3 fill:#c8e6c9
    style R2 fill:#ffccbc
```

**Traditional keyword search:**
- Query: "automobile" → Only finds exact match "automobile"
- Misses: "car", "vehicle", "sedan"

**Embedding-based search:**
- Query: "automobile" → Finds "car", "vehicle", "sedan", "auto"
- Understands semantic meaning

---

## Embedding Models

### Sentence Transformers (Most Popular)

Pre-trained models for various tasks:

| Model | Dimensions | Use Case | Speed |
|-------|-----------|----------|-------|
| `all-MiniLM-L6-v2` | 384 | General purpose, fast | ⚡⚡⚡ |
| `all-mpnet-base-v2` | 768 | Higher quality | ⚡⚡ |
| `multi-qa-mpnet-base-dot-v1` | 768 | Question answering | ⚡⚡ |
| `paraphrase-multilingual-MiniLM-L12-v2` | 384 | Multi-language | ⚡⚡⚡ |

**Trade-offs:**
- Smaller dimensions = Faster, less storage, slightly lower quality
- Larger dimensions = Slower, more storage, higher quality

### Other Embedding Providers

**OpenAI:**
- `text-embedding-ada-002`: 1536 dimensions
- API-based (costs money, requires internet)
- Very high quality

**Cohere:**
- `embed-english-v3.0`: 1024 dimensions
- Optimized for retrieval

**Custom Models:**
- Fine-tuned on your domain
- Best quality for specific use cases

---

## Dimension Selection

### Storage Impact

```python
# Storage per vector = dimensions × 4 bytes (FLOAT32)

MiniLM (384 dim):   384 × 4 = 1,536 bytes = 1.5 KB
MPNet (768 dim):    768 × 4 = 3,072 bytes = 3.0 KB
OpenAI (1536 dim): 1536 × 4 = 6,144 bytes = 6.0 KB

# For 1 million vectors:
MiniLM:  1.5 GB
MPNet:   3.0 GB
OpenAI:  6.0 GB
```

### Performance Impact

Higher dimensions → Slower search (more calculations)

**Rule of Thumb:**
- Start with 384 (MiniLM) for most cases
- Use 768+ only if you need the extra quality
- Consider your dataset size and query volume

---

## Multi-Modal Embeddings

### Text Embeddings (This Module)

```python
model.encode("The cat sat on the mat")
→ [0.23, 0.45, ..., 0.12]  # 384 floats
```

### Image Embeddings (Concept)

```python
clip_model.encode(image)  # CLIP model
→ [0.67, 0.23, ..., 0.91]  # Same space as text!
```

### Audio Embeddings (Concept)

```python
audio_model.encode(audio_clip)
→ [0.12, 0.78, ..., 0.34]
```

**Multi-modal search:** Query with text, find similar images!

---

## Batch Processing

### Why Batch?

**One-at-a-time (slow):**
```python
for text in texts:
    embedding = model.encode(text)  # GPU underutilized
```

**Batched (fast):**
```python
embeddings = model.encode(texts, batch_size=32)  # GPU fully utilized
```

**Speed improvement:** 5-10x faster!

### Optimal Batch Size

- **Too small:** Underutilized GPU
- **Too large:** Out of memory

**Recommended:**
- Start with 32
- Increase to 64-128 if you have GPU memory
- For CPU: 8-16

---

## Caching Strategies

### Why Cache?

Embedding generation is expensive:
- 384-dim embedding: ~10ms per sentence (GPU)
- For 1M documents: ~10,000 seconds = 2.8 hours!

### Caching Architecture

```mermaid
flowchart TB
    subgraph "Ingestion (One-time)"
        Docs["Documents"] --> GenEmb["Generate Embeddings<br/>(Batch Process)"]
        GenEmb --> Store["Store in Milvus"]
    end
    
    subgraph "Search (Real-time)"
        Query["User Query"] --> Cache{"In Cache?"}
        Cache -->|Yes| CachedEmb["Use Cached Embedding"]
        Cache -->|No| GenQuery["Generate Embedding<br/>(Fast - single query)"]
        GenQuery --> AddCache["Add to Cache"]
        CachedEmb --> Search["Search Milvus"]
        AddCache --> Search
    end
    
    Store -."Pre-computed".-> Search
    
    style Store fill:#c8e6c9
    style CachedEmb fill:#bbdefb
```

### Strategy 1: Pre-compute and Store

```python
# Ingestion time: Generate embeddings
embeddings = model.encode(documents)

# Store in Milvus with metadata
collection.insert([doc_ids, titles, embeddings])

# Search time: Only generate query embedding
query_emb = model.encode(query)  # Fast!
results = collection.search(query_emb)
```

### Strategy 2: Application-Level Cache

```python
# Cache in memory (for repeated queries)
cache = {}

def get_embedding(text):
    if text in cache:
        return cache[text]
    
    embedding = model.encode(text)
    cache[text] = embedding
    return embedding
```

### Strategy 3: Embedding Table

For frequent queries, maintain a separate collection:

```
query_embeddings_collection:
  - query_text: "laptop recommendations"
  - embedding: [0.23, ...]
  - last_used: 2024-12-15
```

---

## Production Best Practices

### 1. Model Management

```python
# Load once, reuse everywhere
class EmbeddingService:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.model.eval()  # Inference mode
    
    def encode(self, texts, batch_size=32):
        return self.model.encode(texts, batch_size=batch_size)

# Singleton instance
embedding_service = EmbeddingService()
```

### 2. Error Handling

```python
def safe_encode(texts):
    try:
        return model.encode(texts)
    except RuntimeError as e:
        if "out of memory" in str(e):
            # Reduce batch size and retry
            return model.encode(texts, batch_size=8)
        raise
```

### 3. Progress Tracking

```python
from tqdm import tqdm

def batch_encode(texts, batch_size=32):
    embeddings = []
    for i in tqdm(range(0, len(texts), batch_size)):
        batch = texts[i:i + batch_size]
        emb = model.encode(batch)
        embeddings.extend(emb)
    return embeddings
```

### 4. Normalization

Some models require normalization:

```python
import numpy as np

def normalize(embeddings):
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

# For inner product similarity
normalized_emb = normalize(embeddings)
```

---

## Common Pitfalls

### 1. Dimension Mismatch

```python
# Schema says 384
FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=384)

# But you use 768-dim model
model = SentenceTransformer('all-mpnet-base-v2')  # 768 dims!

# Result: Error on insert!
```

**Solution:** Always verify dimensions match.

### 2. Inconsistent Models

```python
# Ingestion: Use model A
embeddings = model_A.encode(documents)

# Search: Use model B (different embeddings!)
query_emb = model_B.encode(query)

# Result: Poor search quality!
```

**Solution:** Use the SAME model for ingestion and search.

### 3. Not Batching

```python
# Slow
for doc in documents:
    emb = model.encode([doc])  # Each call initializes GPU

# Fast
embeddings = model.encode(documents, batch_size=32)
```

---

## Hands-On Practice

### Exercise 1: Compare Model Dimensions

Try encoding the same text with different models:
- all-MiniLM-L6-v2 (384)
- all-mpnet-base-v2 (768)

Compare:
- Embedding dimensions
- Generation time
- Memory usage

### Exercise 2: Batch Processing

Encode 1000 sentences:
- One-by-one
- Batched (batch_size=32)

Measure time difference.

### Exercise 3: Build Embedding Pipeline

Create a production-ready embedding generator with:
- Model management
- Batch processing
- Progress tracking
- Error handling

---

## Key Takeaways

✅ **Embeddings** convert data to vectors for similarity search  
✅ **Choose model** based on quality vs speed requirements  
✅ **Match dimensions** between model and schema  
✅ **Batch processing** is 5-10x faster  
✅ **Cache embeddings** in Milvus, not regenerate  
✅ **Use same model** for ingestion and search  

---

## Next Steps

- **Module 5:** Similarity metrics (how to compare embeddings)
- **Module 6:** Indexing (fast search at scale)

---

## Resources

- [Sentence Transformers Documentation](https://www.sbert.net/)
- [Hugging Face Model Hub](https://huggingface.co/sentence-transformers)
- [OpenAI Embeddings](https://platform.openai.com/docs/guides/embeddings)
- [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard) (Model rankings)
