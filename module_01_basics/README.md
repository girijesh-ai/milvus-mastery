# Module 1: Milvus Basics

## 🎯 Learning Objectives

By the end of this module, you will:
- ✅ Understand Milvus architecture and components
- ✅ Connect to Milvus (Lite and remote)
- ✅ Create and manage collections
- ✅ Understand the role of schemas and fields

---

## 📚 What is Milvus?

**Milvus** is an open-source vector database designed for:
- **Similarity search** - Find similar items using vector embeddings
- **AI applications** - Power recommendation systems, chatbots, image search
- **Scalability** - Handle billions of vectors efficiently

### Key Concepts

#### **Vectors**
- Mathematical representation of data (text, images, audio)
- Example: Text "cat" → [0.23, 0.89, 0.12, ...]
- Enables semantic similarity search

#### **Collections**
- Like a "table" in traditional databases
- Stores vectors and metadata
- Has a defined schema

#### **Schemas**
- Defines the structure of your collection
- Specifies field names, types, and constraints
- Similar to table schema in SQL

---

## 🏗️ Milvus Architecture

```mermaid
graph TB
    subgraph "Milvus System"
        subgraph "Access Layer"
            Proxy["Proxy<br/>(Load Balancing)"]
        end
        
        subgraph "Coordination Service"
            RootCoord["Root Coordinator<br/>(DDL, Collection Management)"]
            DataCoord["Data Coordinator<br/>(Data Management)"]
            QueryCoord["Query Coordinator<br/>(Query Planning)"]
            IndexCoord["Index Coordinator<br/>(Index Building)"]
        end
        
        subgraph "Worker Nodes"
            QueryNode["Query Nodes<br/>(Search Execution)"]
            DataNode["Data Nodes<br/>(Data Ingestion)"]
            IndexNode["Index Nodes<br/>(Index Building)"]
        end
        
        subgraph "Storage Layer"
            MetaStore["Meta Storage<br/>(etcd)"]
            MessageQueue["Message Queue<br/>(Pulsar/Kafka)"]
            ObjectStore["Object Storage<br/>(S3/MinIO)"]
        end
    end
    
    Client["Client<br/>(pymilvus)"] --> Proxy
    
    Proxy --> RootCoord
    Proxy --> QueryNode
    Proxy --> DataNode
    
    RootCoord --> MetaStore
    DataCoord --> DataNode
    DataCoord --> MetaStore
    QueryCoord --> QueryNode
    IndexCoord --> IndexNode
    
    DataNode --> MessageQueue
    DataNode --> ObjectStore
    QueryNode --> ObjectStore
    IndexNode --> ObjectStore
    
    style Client fill:#e1f5ff
    style Proxy fill:#bbdefb
    style QueryNode fill:#c8e6c9
    style DataNode fill:#fff9c4
    style IndexNode fill:#ffccbc
    style ObjectStore fill:#f3e5f5
```

**Key Components:**

- **Proxy**: Entry point for all client requests (load balancing)
- **Coordinators**: Manage metadata, queries, data, and indexes
- **Worker Nodes**: Execute queries, ingest data, build indexes
- **Storage**: Persistent storage for vectors and metadata

---

## 🚀 Getting Started

### 1. Install Dependencies

```bash
pip install pymilvus==2.6.2
```

### 2. Start Milvus Lite (Local Development)

**Option A: In-Process (Easiest)**
```python
from milvus import default_server

default_server.start()
# Your code here
default_server.stop()
```

**Option B: Standalone Server**
```bash
# Install
pip install milvus-lite

# Start server
python -m milvus_lite.server
```

### 3. Run Your First Example

```bash
cd module_01_basics
python 01_hello_milvus.py
```

---

## 📖 Examples in This Module

### `01_hello_milvus.py`
**What it does:**
- Connects to Milvus
- Creates a simple collection
- Displays collection info
- Cleans up resources

**Key Concepts:**
- Connection management
- Collection lifecycle
- Schema definition

**Run it:**
```bash
python 01_hello_milvus.py
```

---

## 🧪 Hands-On Exercise

### Exercise 1: Modify the Schema

**Task:** Modify `01_hello_milvus.py` to add a new field called `category` (VARCHAR, max_length=64)

**Steps:**
1. Add the field to the schema definition
2. Run the program
3. Verify the field appears in collection info

**Solution Hint:**
```python
FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=64)
```

---

### Exercise 2: Change Vector Dimension

**Task:** Change the vector dimension from 128 to 384 (to match sentence-transformers/all-MiniLM-L6-v2)

**Why?** Different embedding models produce different dimensions:
- all-MiniLM-L6-v2: 384 dimensions
- OpenAI text-embedding-ada-002: 1536 dimensions
- Custom models: varies

**Steps:**
1. Change `dim=128` to `dim=384`
2. Run the program
3. Note the difference in collection schema

---

## 🔍 Understanding the Code

### Connection

```python
connections.connect(
    alias="default",        # Connection name
    host="localhost",       # Milvus server host
    port="19530"           # Default Milvus port
)
```

### Schema Definition

```python
fields = [
    # Primary key (auto-generated)
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
    
    # Text field (metadata)
    FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=512),
    
    # Vector field (embeddings)
    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=128)
]

schema = CollectionSchema(fields=fields, description="My collection")
```

### Collection Creation

```python
collection = Collection(
    name="my_collection",
    schema=schema
)
```

---

## 📊 Comparison: Milvus vs Traditional Databases

| Feature | Traditional DB | Milvus |
|---------|---------------|--------|
| **Data Type** | Rows with columns | Vectors with metadata |
| **Query** | SQL (exact match) | Vector similarity (semantic) |
| **Use Case** | Transactions, CRUD | AI/ML, similarity search |
| **Example** | `SELECT * WHERE name = 'cat'` | Find vectors similar to `[0.2, 0.8, ...]` |

---

## 🎯 Key Takeaways

✅ **Milvus is a vector database** optimized for similarity search  
✅ **Collections** are like tables, with defined schemas  
✅ **Schemas** define fields: scalars (metadata) and vectors  
✅ **Milvus Lite** is perfect for local development  
✅ **pymilvus** is the Python SDK for Milvus  

---

## 📚 Next Steps

Ready for more? Continue to:
- **Module 2:** Deep dive into collections and schemas
- **Module 3:** Explore all data types
- **Module 4:** Learn CRUD operations

---

## 🆘 Troubleshooting

### Error: "Connection refused"
**Solution:** Make sure Milvus Lite is running
```bash
python -m milvus_lite.server
```

### Error: "Collection already exists"
**Solution:** The script drops the collection if it exists. If you see this, it's normal!

### Error: "Module not found: pymilvus"
**Solution:** Install dependencies
```bash
pip install -r ../requirements.txt
```

---

## 🔗 Resources

- [Milvus Official Docs](https://milvus.io/docs)
- [PyMilvus API Reference](https://milvus.io/api-reference/pymilvus/v2.6.x/About.md)
- [Vector Database Tutorial](https://www.pinecone.io/learn/vector-database/)
