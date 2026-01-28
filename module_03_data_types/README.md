# Module 3: Data Types in Milvus

## Learning Objectives

By the end of this module, you will:
- Understand all Milvus data types
- Choose appropriate types for different use cases
- Use ARRAY types effectively (production pattern)
- Design production-ready schemas
- Understand storage and performance implications

## Prerequisites

- Completed Module 1 (Schemas) and Module 2 (CRUD)
- Understanding of data modeling concepts

---

## Milvus Data Types Overview

```mermaid
graph TB
    DataTypes["Milvus Data Types"]
    
    DataTypes --> Scalar["Scalar Types"]
    DataTypes --> Vector["Vector Types"]
    DataTypes --> Collection["Collection Types"]
    
    Scalar --> INT["INT8, INT16, INT32, INT64"]
    Scalar --> FLOAT["FLOAT, DOUBLE"]
    Scalar --> STRING["VARCHAR"]
    Scalar --> BOOL["BOOL"]
    
    Vector --> FloatVec["FLOAT_VECTOR<br/>(Dense)"]
    Vector --> BinaryVec["BINARY_VECTOR<br/>(Compressed)"]
    Vector --> SparseVec["SPARSE_FLOAT_VECTOR"]
    
    Collection --> Array["ARRAY<br/>(Production uses this!)"]
    Collection --> JSON["JSON<br/>(Flexible metadata)"]
    
    style Array fill:#c8e6c9
    style FloatVec fill:#bbdefb
```

---

## Scalar Data Types

### Integer Types

| Type | Range | Size | Use Case |
|------|-------|------|----------|
| `INT8` | -128 to 127 | 1 byte | Small enums, flags |
| `INT16` | -32K to 32K | 2 bytes | Categories, counts |
| `INT32` | -2B to 2B | 4 bytes | IDs, counters |
| `INT64` | Very large | 8 bytes | Primary keys, timestamps |

**Best Practice:** Use INT64 for primary keys (auto_id support)

### Floating Point Types

| Type | Precision | Size | Use Case |
|------|-----------|------|----------|
| `FLOAT` | ~7 digits | 4 bytes | Scores, ratings |
| `DOUBLE` | ~15 digits | 8 bytes | Precise calculations |

### String Type

**VARCHAR**: Variable-length strings

```python
FieldSchema(
    name="title",
    dtype=DataType.VARCHAR,
    max_length=200  # Required parameter
)
```

**Key Points:**
- Must specify `max_length`
- Length affects storage and performance
- Use appropriate limits (64 for categories, 2000 for content)

### Boolean Type

```python
FieldSchema(
    name="is_active",
    dtype=DataType.BOOL
)
```

---

## Vector Data Types

### FLOAT_VECTOR (Most Common)

Dense vector representation for embeddings.

```python
FieldSchema(
    name="embedding",
    dtype=DataType.FLOAT_VECTOR,
    dim=384  # Must match embedding model
)
```

**Dimension Selection:**
- sentence-transformers/all-MiniLM-L6-v2: 384
- OpenAI text-embedding-ada-002: 1536
- BERT-base: 768
- Custom models: varies

**Storage:** dim × 4 bytes per vector (384 dim = 1.5KB per vector)

### BINARY_VECTOR

Compressed vectors (bits instead of floats).

```python
FieldSchema(
    name="binary_embedding",
    dtype=DataType.BINARY_VECTOR,
    dim=256  # Must be multiple of 8
)
```

**Benefits:**
- 32x smaller than FLOAT_VECTOR
- Faster search
- Lower accuracy

**Use Case:** Large-scale systems where storage/speed > precision

### SPARSE_FLOAT_VECTOR

For sparse embeddings (most values are zero).

**Use Case:** BM25, TF-IDF representations

---

## Collection Data Types

### ARRAY Type (Production Pattern!)

Store lists of values - critical for production implementations.

```python
FieldSchema(
    name="location",
    dtype=DataType.ARRAY,
    element_type=DataType.VARCHAR,
    max_capacity=10,  # Max array length
    max_length=50     # Max string length (for VARCHAR elements)
)
```

**Production Use Cases:**
1. **Locations**: `["United States", "Canada"]`
2. **Access Criteria**: Could use for multiple criterias
3. **Tags**: `["urgent", "policy-update"]`

**Array Operations:**
```python
# Filter: Array contains value
expr = 'ARRAY_CONTAINS(location, "United States")'

# Filter: Array is empty (global)
expr = 'ARRAY_LENGTH(location) == 0'

# Combine (production pattern)
expr = '(ARRAY_CONTAINS(location, "US") or ARRAY_LENGTH(location) == 0)'
```

### JSON Type

Flexible metadata storage.

```python
FieldSchema(
    name="metadata",
    dtype=DataType.JSON
)
```

**Benefits:**
- Flexible schema
- Store complex nested data
- Query JSON fields

**Drawbacks:**
- Slower than typed fields
- Less efficient storage

---

## Production Schema Analysis

Let's understand production data type choices:

```python
# Production schema example
fields = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
    FieldSchema(name="article_number", dtype=DataType.VARCHAR, max_length=50),
    FieldSchema(name="chunk", dtype=DataType.VARCHAR, max_length=2000),
    FieldSchema(name="file_url", dtype=DataType.VARCHAR, max_length=500),
    FieldSchema(name="can_read_user_criteria", dtype=DataType.VARCHAR, max_length=100),
    FieldSchema(
        name="location",
        dtype=DataType.ARRAY,
        element_type=DataType.VARCHAR,
        max_capacity=10,
        max_length=50
    ),
    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=384)
]
```

**Design Rationale:**

1. **INT64 for ID**: Standard, supports auto_id
2. **VARCHAR for article_number**: Strings like "KB001"
3. **VARCHAR(2000) for chunk**: Large enough for content
4. **VARCHAR(100) for criteria**: Single criteria string
5. **ARRAY for location**: Multiple countries per document!
6. **FLOAT_VECTOR(384)**: sentence-transformers embedding

**Why ARRAY for location?**
- Documents apply to multiple regions
- `["United States", "Canada"]` in one field
- Easy filtering: `ARRAY_CONTAINS(location, user_location)`
- Empty array = global access

---

## Type Selection Guide

### Primary Key
```python
# Always use INT64 with auto_id
FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True)
```

### Identifiers (non-primary)
```python
# Use VARCHAR for string IDs
FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=50)
```

### Text Content
```python
# Short: VARCHAR(64-200)
FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=200)

# Long: VARCHAR(2000-5000)
FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=2000)
```

### Categories/Tags
```python
# Single category: VARCHAR
FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=50)

# Multiple tags: ARRAY
FieldSchema(
    name="tags",
    dtype=DataType.ARRAY,
    element_type=DataType.VARCHAR,
    max_capacity=10,
    max_length=30
)
```

### Embeddings
```python
# Match your embedding model's output
FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=384)
```

---

## Storage Implications

### Vector Storage

```
FLOAT_VECTOR storage = dim × 4 bytes

Examples:
- dim=384: 1.5 KB per vector
- dim=768: 3 KB per vector
- dim=1536: 6 KB per vector

For 1M vectors with dim=384:
Storage = 1,500,000 KB = ~1.5 GB (vectors only)
```

### VARCHAR Storage

```
Actual storage = string length, not max_length

max_length=2000 doesn't mean 2000 bytes used
Only affects validation and limits
```

**Best Practice:** Set realistic max_length (not too large)

---

## Common Mistakes

### 1. Wrong Array Definition
```python
# Wrong: Missing element_type
FieldSchema(name="locations", dtype=DataType.ARRAY)  # ❌

# Correct
FieldSchema(
    name="locations",
    dtype=DataType.ARRAY,
    element_type=DataType.VARCHAR,  # Required!
    max_capacity=10,
    max_length=50
)  # ✓
```

### 2. Dimension Mismatch
```python
# Schema says dim=384
FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=384)

# But you insert dim=768 vectors
# Result: Error!
```

### 3. Exceeding max_length
```python
# Schema: max_length=100
FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=100)

# Insert: 150 characters
# Result: Error or truncation
```

---

## Hands-On Exercise

**Task:** Design a schema for a movie recommendation system.

**Requirements:**
- Movie ID (string like "MV001")
- Title
- Description (up to 1000 chars)
- Genres (multiple, like ["Action", "Sci-Fi"])
- Release year
- Rating (0.0-10.0)
- Plot embedding (768 dimensions)

**Solution Structure:**
```python
fields = [
    # TODO: Define fields with appropriate types
]
```

---

## Key Takeaways

✅ **INT64** for primary keys  
✅ **VARCHAR** for strings (set realistic max_length)  
✅ **ARRAY** for multi-value fields (locations, tags)  
✅ **FLOAT_VECTOR** for embeddings (match model dimension)  
✅ **Match types** to your data and query patterns  

**Production Pattern:**
- ARRAY for locations (multiple countries)
- VARCHAR for single criterias
- Enables flexible, powerful filtering

---

## Next Steps

- Complete Module 3 interactive notebook
- Practice schema design exercises
- Proceed to Module 9 (Advanced Filtering)
- Apply learning to production patterns

---

## Resources

- [Milvus Data Types Documentation](https://milvus.io/docs/schema.md)
- [Array Type Guide](https://milvus.io/docs/array_data_type.md)
- [Performance Tuning](https://milvus.io/docs/performance_faq.md)
