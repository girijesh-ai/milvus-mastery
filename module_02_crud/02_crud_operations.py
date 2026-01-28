"""
Module 2: CRUD Operations with Milvus
======================================

Purpose:
    Learn to Create, Read, Update, and Delete data in Milvus collections.
    This module demonstrates real-world operations using actual embeddings
    from sentence-transformers.

Learning Objectives:
    - Insert vectors and metadata
    - Perform similarity searches
    - Filter results with expressions
    - Update and delete records
    - Understand batch operations

Prerequisites:
    - Completed Module 1 (Schemas and Collections)
    - sentence-transformers installed
    - Basic understanding of embeddings

Author: Staff Engineer - Milvus Training
"""

import logging
from pathlib import Path
from typing import List, Dict, Any
import numpy as np

from pymilvus import (
    connections,
    utility,
    Collection,
    FieldSchema,
    CollectionSchema,
    DataType,
    MilvusException
)
from sentence_transformers import SentenceTransformer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class HRDocumentStore:
    """
    HR Document storage and retrieval system.
    
    Demonstrates CRUD operations in a real-world context similar to
    Enterprise's HR knowledge base implementation.
    """
    
    COLLECTION_NAME = "hr_documents"
    VECTOR_DIM = 384  # sentence-transformers/all-MiniLM-L6-v2
    
    def __init__(self):
        """Initialize document store with embedding model."""
        self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.collection = None
        
    def connect(self) -> bool:
        """Connect to Milvus Lite (embedded mode)."""
        try:
            data_dir = Path("./milvus_data")
            data_dir.mkdir(exist_ok=True)
            
            connections.connect(
                alias="default",
                uri=str(data_dir / "milvus.db")
            )
            logger.info("Connected to Milvus")
            return True
        except MilvusException as e:
            logger.error(f"Connection failed: {e}")
            return False
            
    def create_collection(self) -> bool:
        """Create HR documents collection with schema."""
        try:
            # Drop if exists
            if utility.has_collection(self.COLLECTION_NAME):
                utility.drop_collection(self.COLLECTION_NAME)
                logger.info(f"Dropped existing collection: {self.COLLECTION_NAME}")
            
            # Define schema
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=50),
                FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=200),
                FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=2000),
                FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=50),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.VECTOR_DIM)
            ]
            
            schema = CollectionSchema(
                fields=fields,
                description="HR documents with semantic search capabilities"
            )
            
            self.collection = Collection(name=self.COLLECTION_NAME, schema=schema)
            logger.info(f"Collection '{self.COLLECTION_NAME}' created")
            
            # Create index for fast search (FLAT index for Milvus Lite)
            index_params = {
                "metric_type": "COSINE",
                "index_type": "FLAT",  # Milvus Lite supports: FLAT, HNSW, AUTOINDEX
                "params": {}
            }
            self.collection.create_index(field_name="embedding", index_params=index_params)
            logger.info("Index created")
            
            return True
        except MilvusException as e:
            logger.error(f"Collection creation failed: {e}")
            return False
            
    def insert_documents(self, documents: List[Dict[str, str]]) -> bool:
        """
        Insert documents with automatic embedding generation.
        
        Args:
            documents: List of dicts with keys: doc_id, title, content, category
            
        Returns:
            bool: Success status
        """
        try:
            logger.info(f"Inserting {len(documents)} documents...")
            
            # Extract fields
            doc_ids = [doc["doc_id"] for doc in documents]
            titles = [doc["title"] for doc in documents]
            contents = [doc["content"] for doc in documents]
            categories = [doc["category"] for doc in documents]
            
            # Generate embeddings (combine title + content for better semantics)
            texts_to_embed = [f"{doc['title']}. {doc['content']}" for doc in documents]
            embeddings = self.model.encode(texts_to_embed)
            
            # Prepare data in Milvus format (list of lists)
            data = [
                doc_ids,
                titles,
                contents,
                categories,
                embeddings.tolist()
            ]
            
            # Insert and flush
            self.collection.insert(data)
            self.collection.flush()
            
            logger.info(f"Inserted {len(documents)} documents successfully")
            logger.info(f"Total entities in collection: {self.collection.num_entities}")
            
            return True
        except Exception as e:
            logger.error(f"Insertion failed: {e}")
            return False
            
    def search(self, query: str, category_filter: str = None, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Perform semantic search with optional filtering.
        
        Args:
            query: Search query text
            category_filter: Optional category to filter by
            top_k: Number of results to return
            
        Returns:
            List of search results with scores
        """
        try:
            # Load collection (required before search)
            self.collection.load()
            
            # Generate query embedding
            query_embedding = self.model.encode([query])
            
            # Build filter expression
            filter_expr = f'category == "{category_filter}"' if category_filter else None
            
            # Search parameters
            search_params = {
                "metric_type": "COSINE",
                "params": {"nprobe": 10}
            }
            
            logger.info(f"Searching for: '{query}'")
            if filter_expr:
                logger.info(f"Filter: {filter_expr}")
            
            # Execute search
            results = self.collection.search(
                data=query_embedding,
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                expr=filter_expr,
                output_fields=["doc_id", "title", "content", "category"]
            )
            
            # Process results
            processed_results = []
            for hits in results:
                for hit in hits:
                    processed_results.append({
                        "doc_id": hit.entity.get("doc_id"),
                        "title": hit.entity.get("title"),
                        "content": hit.entity.get("content"),
                        "category": hit.entity.get("category"),
                        "score": hit.score
                    })
            
            logger.info(f"Found {len(processed_results)} results")
            return processed_results
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []
            
    def delete_documents(self, doc_ids: List[str]) -> bool:
        """
        Delete documents by their IDs.
        
        Args:
            doc_ids: List of document IDs to delete
            
        Returns:
            bool: Success status
        """
        try:
            # Build delete expression
            expr = f'doc_id in {doc_ids}'
            
            logger.info(f"Deleting documents: {doc_ids}")
            self.collection.delete(expr)
            self.collection.flush()
            
            logger.info(f"Deleted documents successfully")
            logger.info(f"Remaining entities: {self.collection.num_entities}")
            
            return True
        except Exception as e:
            logger.error(f"Deletion failed: {e}")
            return False
            
    def disconnect(self):
        """Disconnect from Milvus."""
        connections.disconnect("default")
        logger.info("Disconnected from Milvus")


def demonstrate_crud_operations():
    """
    Demonstrate all CRUD operations in sequence.
    """
    logger.info("=" * 80)
    logger.info("MODULE 2: CRUD OPERATIONS DEMONSTRATION")
    logger.info("=" * 80)
    
    # Initialize
    store = HRDocumentStore()
    
    if not store.connect():
        logger.error("Failed to connect")
        return
        
    if not store.create_collection():
        logger.error("Failed to create collection")
        store.disconnect()
        return
    
    # === CREATE: Insert Documents ===
    logger.info("\n" + "=" * 80)
    logger.info("OPERATION 1: CREATE (Insert Documents)")
    logger.info("=" * 80)
    
    hr_documents = [
        {
            "doc_id": "HR001",
            "title": "Annual Leave Policy",
            "content": "Employees are entitled to 15 days of paid annual leave per year. Leave can be carried over for one year.",
            "category": "Time Off"
        },
        {
            "doc_id": "HR002",
            "title": "Health Insurance Benefits",
            "content": "Full-time employees receive comprehensive health insurance including medical, dental, and vision coverage.",
            "category": "Benefits"
        },
        {
            "doc_id": "HR003",
            "title": "Remote Work Policy",
            "content": "Employees may work remotely up to 3 days per week with manager approval. Remote work equipment is provided.",
            "category": "Work Arrangements"
        },
        {
            "doc_id": "HR004",
            "title": "Performance Review Process",
            "content": "Annual performance reviews occur in December. Employees receive feedback and set goals for the coming year.",
            "category": "Performance"
        },
        {
            "doc_id": "HR005",
            "title": "Professional Development",
            "content": "Company provides $1000 annual budget for professional development including courses, conferences, and certifications.",
            "category": "Development"
        }
    ]
    
    if not store.insert_documents(hr_documents):
        logger.error("Failed to insert documents")
        store.disconnect()
        return
    
    # === READ: Search Documents ===
    logger.info("\n" + "=" * 80)
    logger.info("OPERATION 2: READ (Search Documents)")
    logger.info("=" * 80)
    
    # Search 1: General query
    logger.info("\nSearch 1: General query")
    results = store.search("How much vacation time do I get?", top_k=3)
    for i, result in enumerate(results, 1):
        logger.info(f"\n  Result {i}:")
        logger.info(f"    Doc ID: {result['doc_id']}")
        logger.info(f"    Title: {result['title']}")
        logger.info(f"    Score: {result['score']:.4f}")
        logger.info(f"    Content: {result['content'][:80]}...")
    
    # Search 2: With category filter
    logger.info("\nSearch 2: Filtered by category")
    results = store.search("employee benefits", category_filter="Benefits", top_k=3)
    for i, result in enumerate(results, 1):
        logger.info(f"\n  Result {i}:")
        logger.info(f"    Doc ID: {result['doc_id']}")
        logger.info(f"    Title: {result['title']}")
        logger.info(f"    Category: {result['category']}")
        logger.info(f"    Score: {result['score']:.4f}")
    
    # === DELETE: Remove Document ===
    logger.info("\n" + "=" * 80)
    logger.info("OPERATION 3: DELETE (Remove Documents)")
    logger.info("=" * 80)
    
    if not store.delete_documents(["HR003"]):
        logger.error("Failed to delete documents")
    
    # Verify deletion
    logger.info("\nVerifying deletion with search...")
    results = store.search("remote work", top_k=3)
    logger.info(f"Results after deletion: {len(results)}")
    for result in results:
        logger.info(f"  Found: {result['doc_id']} - {result['title']}")
    
    # Cleanup
    logger.info("\n" + "=" * 80)
    logger.info("CLEANUP")
    logger.info("=" * 80)
    
    utility.drop_collection(store.COLLECTION_NAME)
    logger.info(f"Dropped collection: {store.COLLECTION_NAME}")
    
    store.disconnect()
    
    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("MODULE 2 COMPLETE!")
    logger.info("=" * 80)
    logger.info("\nWhat you learned:")
    logger.info("  1. CREATE: Insert documents with automatic embeddings")
    logger.info("  2. READ: Perform semantic similarity searches")
    logger.info("  3. FILTER: Apply category filters during search")
    logger.info("  4. DELETE: Remove documents by expression")
    logger.info("\nKey Concepts:")
    logger.info("  - Data format: List of lists")
    logger.info("  - Embeddings: Generated from sentence-transformers")
    logger.info("  - Search: COSINE similarity metric")
    logger.info("  - Filtering: Boolean expressions")
    logger.info("\nNext Steps:")
    logger.info("  - Module 3: Explore all data types in depth")
    logger.info("  - Module 9: Advanced filtering (Enterprise patterns)")


if __name__ == "__main__":
    try:
        demonstrate_crud_operations()
    except KeyboardInterrupt:
        logger.warning("\nProgram interrupted")
        connections.disconnect("default")
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        connections.disconnect("default")
