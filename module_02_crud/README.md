# Module 2: CRUD Operations - Working with Data

## Learning Objectives

By the end of this module, you will:
- Insert vectors and metadata into collections
- Query data using vector similarity search
- Update and delete records
- Understand batch operations for efficiency
- Apply filtering during search
- Handle data properly in production scenarios

## Prerequisites

- Completed Module 1 (Schemas and Collections)
- Understanding of vector embeddings concept
- Familiarity with Python lists and dictionaries

---

## What is CRUD?

**CRUD** = Create, Read, Update, Delete

These are the four fundamental operations for persistent storage:

| Operation | What It Does | Milvus Method |
|-----------|-------------|---------------|
| **Create** | Insert new data | `collection.insert()` |
| **Read** | Query/search data | `collection.search()`, `collection.query()` |
| **Update** | Modify existing data | `collection.upsert()` |
| **Delete** | Remove data | `collection.delete()` |

---

## Module Structure

### Part 1: Inserting Data (Create)
- Single record insertion
- Batch insertion (recommended)
- Embedding generation
- Data validation

### Part 2: Searching Data (Read)
- Vector similarity search
- Similarity metrics (COSINE, L2, IP)
- Top-K results
- Search parameters (nprobe)

### Part 3: Querying with Filters
- Scalar field filtering
- Boolean expressions
- Combining filters
- Query vs Search

### Part 4: Updating and Deleting
- Upsert operations
- Delete by ID
- Delete by expression
- Data consistency

---

## Key Concepts

### Vector Similarity Search

Unlike traditional databases (exact match), Milvus finds **similar** vectors:

```python
# Traditional DB
SELECT * FROM users WHERE name = "John"  # Exact match

# Milvus
collection.search(
    data=[embedding],  # Find vectors similar to this
    limit=10          # Return top 10 matches
)
```

### Similarity Metrics

| Metric | Range | Use Case |
|--------|-------|----------|
| **COSINE** | [-1, 1] | Text embeddings (direction matters) |
| **L2** (Euclidean) | [0, ∞) | Image, general purpose (distance) |
| **IP** (Inner Product) | (-∞, ∞) | Normalized vectors |

**Staff Engineer Insight:** 
- COSINE is most common for text (sentence-transformers)
- L2 for images and spatial data
- IP when vectors are pre-normalized

### Data Format

Milvus expects data as **lists of lists**:

```python
data = [
    ["text1", "text2", "text3"],           # Field 1 values
    [[0.1, 0.2, ...], [0.3, 0.4, ...]],   # Field 2 values (vectors)
]

# Each inner list contains values for ONE field across ALL entities
```

---

## Interactive Learning

This module includes:
1. **Jupyter Notebook** - Step-by-step interactive learning
2. **Python Script** - Complete working example
3. **Hands-on Exercises** - Apply what you learn

**Start with:** `module_02_interactive.ipynb`

---

## Real-World Application

Consider a document search system (like a production retrieval system):

```python
# 1. Insert documents (CREATE)
collection.insert([
    ["KB001", "KB002"],                    # article_numbers
    ["Annual leave policy...", "..."],     # chunks
    [embed("Annual leave..."), embed("...")]  # embeddings
])

# 2. Search for similar content (READ)
query = "What is the vacation policy?"
results = collection.search(
    data=[embed(query)],
    anns_field="embedding",
    limit=5
)

# 3. Update a document (UPDATE)
collection.upsert([...])  # New version

# 4. Delete outdated content (DELETE)
collection.delete("article_number in ['KB001']")
```

---

## Production Best Practices

### Batch Operations
```python
# Bad: Insert one at a time (slow)
for item in data:
    collection.insert([item])  # Many round trips

# Good: Batch insert (fast)
collection.insert(data)  # Single transaction
```

### Error Handling
```python
try:
    collection.insert(data)
    collection.flush()  # Ensure data is persisted
except MilvusException as e:
    logger.error(f"Insert failed: {e}")
    # Retry logic or alert
```

### Data Validation
```python
# Validate before insert
assert len(embeddings) == vector_dim, "Dimension mismatch"
assert len(texts) == len(embeddings), "Length mismatch"
```

---

## Common Pitfalls

### 1. Forgetting to Load Collection
```python
collection.load()  # Required before search!
```

### 2. Wrong Data Format
```python
# Wrong: List of dicts
data = [{"text": "...", "embedding": [...]}]  # ❌

# Correct: List of lists
data = [
    ["..."],      # text values
    [[...]]       # embedding values
]  # ✓
```

### 3. Dimension Mismatch
```python
# Schema says dim=384, but you insert dim=128
# Result: Error!
```

---

## Next Steps

After completing this module:
1. Practice with your own data
2. Experiment with different similarity metrics
3. Try filtering with complex expressions
4. Proceed to Module 3 (Data Types)

---

## Quick Reference

### Essential Commands

```python
# Insert
collection.insert(data)
collection.flush()

# Search (vector similarity)
collection.search(
    data=[query_vector],
    anns_field="embedding",
    param={"metric_type": "COSINE", "params": {"nprobe": 10}},
    limit=10
)

# Query (scalar filtering)
collection.query(
    expr="id > 100",
    output_fields=["id", "text"]
)

# Delete
collection.delete(expr="id in [1, 2, 3]")
```

---

## Resources

- [Milvus Insert Documentation](https://milvus.io/docs/insert-update-delete.md)
- [Search Parameters Guide](https://milvus.io/docs/search.md)
- [Query Filtering](https://milvus.io/docs/boolean.md)
