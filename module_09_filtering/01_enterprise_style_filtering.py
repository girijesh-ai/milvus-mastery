"""
Module 9: Advanced Metadata Filtering - Production Access Control
==================================================================

Purpose:
    Demonstrate production-grade access control and metadata filtering
    as implemented in real-world HR knowledge base systems.

Key Concepts:
    - User criteria-based access control
    - Location-based filtering with array operations
    - Multi-level permission systems
    - Filter expression composition

This module mirrors real-world implementations where:
    - Users have different access levels (employee, manager, HR admin)
    - Content is restricted by geography (US, India, Global)
    - Access control is enforced at the database level

Author: Staff Engineer - Advanced Milvus Training
"""

import logging
from typing import List, Dict, Any, Optional

from pymilvus import (
    connections,
    Collection,
    FieldSchema,
    CollectionSchema,
    DataType,
    utility,
    MilvusException
)
from sentence_transformers import SentenceTransformer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class UserProfile:
    """
    Represents a user's access profile.
    
    In production systems, this would be fetched from an identity provider
    (e.g., Okta, ServiceNow) based on the authenticated user's session.
    """
    
    def __init__(self, user_id: str, criterias: List[str], location: str):
        """
        Initialize user profile.
        
        Args:
            user_id: Unique user identifier
            criterias: List of access criteria (e.g., ["US_EMPLOYEE", "MANAGER"])
            location: User's primary location (e.g., "United States")
        """
        self.user_id = user_id
        self.criterias = criterias
        self.location = location
        
    def __repr__(self):
        return f"UserProfile(id={self.user_id}, criterias={self.criterias}, location={self.location})"


class HRKnowledgeBase:
    """
    Production HR Knowledge Base with access control.
    
    This class demonstrates production patterns for:
    - Schema design with access control fields
    - Data ingestion with metadata
    - Filtered semantic search
    - Multi-tenant access control
    """
    
    COLLECTION_NAME = "hr_knowledge_base"
    VECTOR_DIM = 384  # Dimension for sentence-transformers/all-MiniLM-L6-v2
    
    def __init__(self, model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'):
        """
        Initialize the HR Knowledge Base.
        
        Args:
            model_name: Name of the sentence transformer model for embeddings
        """
        self.model = SentenceTransformer(model_name)
        self.collection: Optional[Collection] = None
        
    def connect(self) -> bool:
        """
        Establish connection to Milvus (embedded mode).
        
        Returns:
            bool: Connection success status
        """
        try:
            from pathlib import Path
            
            logger.info("Connecting to Milvus Lite (embedded mode)...")
            
            # Create data directory
            data_dir = Path("./milvus_data")
            data_dir.mkdir(exist_ok=True)
            
            # Connect using embedded Milvus Lite
            connections.connect(
                alias="default",
                uri=str(data_dir / "milvus.db")
            )
            
            logger.info("Connected successfully")
            return True
        except MilvusException as e:
            logger.error(f"Connection failed: {e}")
            return False
            
    def create_collection(self) -> bool:
        """
        Create HR knowledge base collection with access control schema.
        
        Schema Design:
            - id: Primary key (auto-generated)
            - article_number: Knowledge base article ID
            - chunk: Text content chunk
            - file_url: Source document URL
            - can_read_user_criteria: Access control criteria (empty = public)
            - location: Geographic restrictions (array, empty = global)
            - embedding: Vector representation for semantic search
            
        Returns:
            bool: Collection creation success status
        """
        try:
            # Drop existing collection
            if utility.has_collection(self.COLLECTION_NAME):
                logger.info(f"Dropping existing collection '{self.COLLECTION_NAME}'")
                utility.drop_collection(self.COLLECTION_NAME)
            
            # Define schema fields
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
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.VECTOR_DIM)
            ]
            
            schema = CollectionSchema(
                fields=fields,
                description="HR Knowledge Base with multi-level access control"
            )
            
            self.collection = Collection(name=self.COLLECTION_NAME, schema=schema)
            logger.info(f"Collection '{self.COLLECTION_NAME}' created successfully")
            return True
            
        except MilvusException as e:
            logger.error(f"Failed to create collection: {e}")
            return False
            
    def insert_sample_data(self) -> bool:
        """
        Insert sample HR articles with varying access levels.
        
        This simulates a real HR knowledge base with:
        - Public articles (empty criteria and location)
        - Country-specific articles
        - Role-specific articles (manager, HR admin)
        - Multi-region articles
        
        Returns:
            bool: Insertion success status
        """
        try:
            logger.info("Inserting sample HR articles...")
            
            articles = [
                {
                    "article_number": "KB001",
                    "chunk": "Annual leave policy: Employees are entitled to 15 days of paid leave per year.",
                    "file_url": "https://hr.company.com/kb/KB001",
                    "can_read_user_criteria": "",  # Public
                    "location": []  # Global
                },
                {
                    "article_number": "KB002",
                    "chunk": "US health insurance benefits include medical, dental, and vision coverage.",
                    "file_url": "https://hr.company.com/kb/KB002",
                    "can_read_user_criteria": "US_EMPLOYEE",
                    "location": ["United States"]
                },
                {
                    "article_number": "KB003",
                    "chunk": "India employees receive festival allowances and transportation benefits.",
                    "file_url": "https://hr.company.com/kb/KB003",
                    "can_read_user_criteria": "INDIA_EMPLOYEE",
                    "location": ["India"]
                },
                {
                    "article_number": "KB004",
                    "chunk": "Manager guidelines for performance reviews and employee evaluations.",
                    "file_url": "https://hr.company.com/kb/KB004",
                    "can_read_user_criteria": "MANAGER",
                    "location": []
                },
                {
                    "article_number": "KB005",
                    "chunk": "North America remote work policy allows up to 3 days per week remote.",
                    "file_url": "https://hr.company.com/kb/KB005",
                    "can_read_user_criteria": "REMOTE_ELIGIBLE",
                    "location": ["United States", "Canada"]
                },
                {
                    "article_number": "KB006",
                    "chunk": "Confidential HR policy on employee termination procedures.",
                    "file_url": "https://hr.company.com/kb/KB006",
                    "can_read_user_criteria": "HR_ADMIN",
                    "location": []
                }
            ]
            
            # Generate embeddings
            chunks = [article["chunk"] for article in articles]
            embeddings = self.model.encode(chunks)
            
            # Prepare data for insertion
            data = [
                [article["article_number"] for article in articles],
                chunks,
                [article["file_url"] for article in articles],
                [article["can_read_user_criteria"] for article in articles],
                [article["location"] for article in articles],
                embeddings.tolist()
            ]
            
            self.collection.insert(data)
            self.collection.flush()
            
            logger.info(f"Inserted {len(articles)} articles")
            logger.info(f"Total entities: {self.collection.num_entities}")
            
            # Create index for efficient vector search
            logger.info("Creating vector index...")
            index_params = {
                "metric_type": "COSINE",
                "index_type": "IVF_FLAT",
                "params": {"nlist": 128}
            }
            self.collection.create_index(field_name="embedding", index_params=index_params)
            self.collection.load()
            logger.info("Index created and collection loaded")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to insert data: {e}")
            return False
            
    def build_filter_expression(self, user: UserProfile) -> str:
        """
        Build Milvus filter expression based on user profile.
        
        Filter Logic:
            1. can_read_user_criteria: User must have at least one matching criteria,
               OR the field is empty (public access)
            2. location: Article location must match user's location,
               OR location array is empty (global access)
               
        This implements defense-in-depth: even if semantic search returns
        a chunk, it won't be visible unless the user has access rights.
        
        Args:
            user: User profile with access criteria and location
            
        Returns:
            str: Milvus filter expression
        """
        # Build criteria filter
        criteria_list = ", ".join([f"'{c}'" for c in user.criterias])
        criteria_filter = (
            f"(can_read_user_criteria in [{criteria_list}] "
            f"or can_read_user_criteria == '')"
        )
        
        # Build location filter
        location_filter = (
            f"(ARRAY_CONTAINS(location, '{user.location}') "
            f"or ARRAY_LENGTH(location) == 0)"
        )
        
        # Combine with AND
        filter_expr = f"{criteria_filter} AND {location_filter}"
        
        return filter_expr
        
    def search(self, query: str, user: UserProfile, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Perform filtered semantic search.
        
        Flow:
            1. Generate embedding for query
            2. Build filter expression from user profile
            3. Execute vector search with filters
            4. Return results with metadata
            
        Args:
            query: Search query text
            user: User profile for access control
            top_k: Number of results to return
            
        Returns:
            List of search results with metadata
        """
        logger.info(f"Search query: '{query}'")
        logger.info(f"User profile: {user}")
        
        # Generate query embedding
        query_embedding = self.model.encode([query])
        
        # Build filter
        filter_expr = self.build_filter_expression(user)
        logger.info(f"Filter expression: {filter_expr}")
        
        # Search parameters
        search_params = {"metric_type": "COSINE", "params": {"nprobe": 3}}
        
        # Execute search
        results = self.collection.search(
            data=query_embedding,
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=filter_expr,
            output_fields=["article_number", "chunk", "can_read_user_criteria", "location"]
        )
        
        # Process results
        processed_results = []
        for hits in results:
            for hit in hits:
                processed_results.append({
                    "article_number": hit.entity.get('article_number'),
                    "score": hit.score,
                    "content": hit.entity.get('chunk'),
                    "criteria": hit.entity.get('can_read_user_criteria') or '(Public)',
                    "location": hit.entity.get('location') or '(Global)'
                })
                
        return processed_results
        
    def disconnect(self):
        """Disconnect from Milvus."""
        connections.disconnect("default")
        logger.info("Disconnected from Milvus")


def demonstrate_access_control():
    """
    Demonstrate access control with different user profiles.
    
    Scenarios:
        1. Regular US employee searching for benefits
        2. Manager with elevated permissions
        3. India employee (location-based filtering)
        4. Regular employee trying to access restricted content
    """
    logger.info("=" * 80)
    logger.info("ADVANCED METADATA FILTERING - ACCESS CONTROL DEMONSTRATION")
    logger.info("=" * 80)
    
    # Initialize knowledge base
    kb = HRKnowledgeBase()
    
    if not kb.connect():
        logger.error("Failed to connect to Milvus")
        return
        
    if not kb.create_collection():
        logger.error("Failed to create collection")
        kb.disconnect()
        return
        
    if not kb.insert_sample_data():
        logger.error("Failed to insert data")
        kb.disconnect()
        return
    
    # Scenario 1: Regular US employee
    logger.info("\n" + "=" * 80)
    logger.info("SCENARIO 1: Regular US Employee")
    logger.info("=" * 80)
    
    us_employee = UserProfile(
        user_id="emp001",
        criterias=["US_EMPLOYEE"],
        location="United States"
    )
    
    results = kb.search("employee benefits", us_employee)
    logger.info(f"\nFound {len(results)} results:")
    for i, result in enumerate(results, 1):
        logger.info(f"\n  Result {i}:")
        logger.info(f"    Article: {result['article_number']}")
        logger.info(f"    Score: {result['score']:.4f}")
        logger.info(f"    Content: {result['content'][:80]}...")
        logger.info(f"    Access Level: {result['criteria']}")
        logger.info(f"    Location: {result['location']}")
    
    # Scenario 2: Manager with multiple permissions
    logger.info("\n" + "=" * 80)
    logger.info("SCENARIO 2: Manager (Multiple Criteria)")
    logger.info("=" * 80)
    
    manager = UserProfile(
        user_id="mgr001",
        criterias=["US_EMPLOYEE", "MANAGER", "REMOTE_ELIGIBLE"],
        location="United States"
    )
    
    results = kb.search("performance review", manager)
    logger.info(f"\nFound {len(results)} results:")
    for i, result in enumerate(results, 1):
        logger.info(f"\n  Result {i}:")
        logger.info(f"    Article: {result['article_number']}")
        logger.info(f"    Access Level: {result['criteria']}")
    
    # Scenario 3: India employee (location filtering)
    logger.info("\n" + "=" * 80)
    logger.info("SCENARIO 3: India Employee (Location-Based Filtering)")
    logger.info("=" * 80)
    
    india_employee = UserProfile(
        user_id="emp002",
        criterias=["INDIA_EMPLOYEE"],
        location="India"
    )
    
    results = kb.search("benefits", india_employee)
    logger.info(f"\nFound {len(results)} results (should exclude US-specific content):")
    for i, result in enumerate(results, 1):
        logger.info(f"\n  Result {i}:")
        logger.info(f"    Article: {result['article_number']}")
        logger.info(f"    Location: {result['location']}")
    
    # Scenario 4: Access denied scenario
    logger.info("\n" + "=" * 80)
    logger.info("SCENARIO 4: Access Denied (HR Admin Content)")
    logger.info("=" * 80)
    
    results = kb.search("termination procedures", us_employee)
    logger.info(f"\nFound {len(results)} results (HR_ADMIN content should be hidden):")
    for i, result in enumerate(results, 1):
        logger.info(f"\n  Result {i}:")
        logger.info(f"    Article: {result['article_number']}")
        logger.info(f"    Access Level: {result['criteria']}")
    
    # Cleanup
    logger.info("\n" + "=" * 80)
    kb.disconnect()
    
    logger.info("=" * 80)
    logger.info("DEMONSTRATION COMPLETE")
    logger.info("=" * 80)
    logger.info("\nKey Learnings:")
    logger.info("  1. Access control enforced at database level (not application)")
    logger.info("  2. Filter expressions combine user criteria AND location")
    logger.info("  3. Empty criteria/location = public/global access")
    logger.info("  4. Defense-in-depth: filters applied before semantic search")
    logger.info("\nProduction Considerations:")
    logger.info("  - Cache user profiles to reduce ServiceNow/IAM lookups")
    logger.info("  - Use connection pooling for high-concurrency scenarios")
    logger.info("  - Monitor query performance (add indexes as needed)")
    logger.info("  - Audit access attempts for compliance")


if __name__ == "__main__":
    try:
        demonstrate_access_control()
    except KeyboardInterrupt:
        logger.warning("\nProgram interrupted by user")
        connections.disconnect("default")
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        connections.disconnect("default")
