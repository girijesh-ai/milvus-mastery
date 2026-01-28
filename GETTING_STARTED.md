# Professional Milvus Learning - Staff Engineer Approach

## Code Quality Standards

All code examples in this repository follow professional engineering standards:

### Code Style
- **No emojis in code** - Keep code professional and clean
- **Proper logging** - Use Python's logging module, not print statements  
- **Type hints** - Document function signatures with types
- **Error handling** - Comprehensive try-except with specific exceptions
- **Documentation** - Docstrings for all classes and public methods
- **Class-based design** - Encapsulate functionality in well-designed classes

### Architecture Patterns
- **Separation of concerns** - Each class has a single responsibility
- **Connection management** - Explicit connect/disconnect lifecycle
- **Resource cleanup** - Always clean up resources (collections, connections)
- **Configuration** - Environment variables for configuration
- **Production-ready** - Code patterns match real-world implementations

## Quick Start

### 1. Initial Setup

```bash
# Install Milvus Lite and dependencies
uv pip install -r requirements.txt

# Verify installation
python -c "import pymilvus; print(f'pymilvus {pymilvus.__version__}')"
```

### 2. Start Milvus Lite

```bash
# Option A: Use the setup script (recommended for first time)
python setup_milvus_lite.py

# Option B: Manual start (in a separate terminal)
python -c "from milvus import default_server; default_server.start(); import time; time.sleep(999999)"
```

### 3. Run Examples

```bash
# Module 1: Basics
python module_01_basics/01_hello_milvus.py

# Module 9: Advanced Filtering (Production patterns)
python module_09_filtering/01_enterprise_style_filtering.py
```

## Learning Path

### Phase 1: Fundamentals (Start Here)
1. **setup_milvus_lite.py** - Set up your development environment
2. **module_01_basics/01_hello_milvus.py** - Understand collections and schemas

### Phase 2: Advanced Filtering (Critical for Production)
3. **module_09_filtering/01_enterprise_style_filtering.py** - Production access control patterns

### Phase 3: Additional Modules (To Be Created)
- Modules 2-8: CRUD, embeddings, similarity search, index optimization
- Modules 10-16: Hybrid search, partitions, performance tuning

## Key Concepts from Production Implementation

### 1. Schema Design
```python
# Access control fields
can_read_user_criteria: VARCHAR  # User permission level
location: ARRAY<VARCHAR>         # Geographic restrictions

# Empty values = public/global access
# This is a common pattern in production systems
```

### 2. Filter Expression Pattern
```python
# Criteria check: user must have permission OR content is public
criteria_filter = "(can_read_user_criteria in ['EMP', 'MGR'] or can_read_user_criteria == '')"

# Location check: content applies to user's location OR is global
location_filter = "(ARRAY_CONTAINS(location, 'US') or ARRAY_LENGTH(location) == 0)"

# Combine with AND
filter = f"{criteria_filter} AND {location_filter}"
```

### 3. Production Patterns
- **Cache user profiles** - Reduce IAM/ServiceNow lookups
- **Connection pooling** - Reuse connections for better performance  
- **Defense-in-depth** - Apply filters at database level, not just app level
- **Audit logging** - Track access attempts for compliance

## Code Structure

Each module follows this pattern:
```python
class ExampleClass:
    """
    Clear class-level documentation.
    Explains purpose, responsibilities, and usage.
    """
    
    def __init__(self, config):
        """Initialize with configuration."""
        self.config = config
        
    def connect(self) -> bool:
        """
        Connect to Milvus.
        
        Returns:
            bool: Connection success status
        """
        try:
            # Implementation
            return True
        except MilvusException as e:
            logger.error(f"Connection failed: {e}")
            return False
            
    def disconnect(self):
        """Clean up resources."""
        # Always disconnect
```

## Troubleshooting

### Connection Errors
```
Error: Connection refused on localhost:19530
```
**Solution:** Ensure Milvus Lite is running
```bash
python setup_milvus_lite.py
```

### Import Errors
```
Error: No module named 'milvus'
```
**Solution:** Install missing package
```bash
uv pip install milvus
```

### Memory Issues
```
Warning: Torch not using CUDA
```
**Solution:** This is normal for CPU-only systems. Sentence transformers will use CPU, which is fine for learning.

## Next Steps

1. Complete Module 1 to understand Milvus fundamentals
2. Study Module 9 to learn production access control patterns
3. Build your own retrieval system using these patterns

## Resources

- [Milvus Documentation](https://milvus.io/docs)
- [PyMilvus API Reference](https://milvus.io/api-reference/pymilvus/v2.6.x/About.md)
- [Sentence Transformers](https://www.sbert.net/)
