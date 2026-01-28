"""
Module 1: Hello Milvus - First Connection and Collection
=========================================================

Purpose:
    Demonstrate fundamental Milvus operations using Milvus Lite.
    This example shows connection management, schema definition,
    and basic collection operations.

Key Concepts:
    - Milvus Lite: Embedded vector database (no separate server)
    - Collection: Container for vectors and metadata
    - Schema: Defines structure of your data
    - Connection lifecycle: Connect -> Work -> Disconnect

Author: Staff Engineer - Milvus Training
"""

import logging
import sys
from typing import Optional

from pymilvus import (
    connections,
    utility,
    Collection,
    FieldSchema,
    CollectionSchema,
    DataType,
    MilvusException
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MilvusBasicExample:
    """
    Demonstrates basic Milvus operations using Milvus Lite.
    
    This class encapsulates connection management and basic CRUD operations
    needed to get started with Milvus.
    """
    
    def __init__(self, collection_name: str = "hello_milvus"):
        """
        Initialize the Milvus example.
        
        Args:
            collection_name: Name of the collection to create
        """
        self.collection_name = collection_name
        self.collection: Optional[Collection] = None
        
    def connect(self) -> bool:
        """
        Establish connection to Milvus Lite (embedded mode).
        
        Milvus Lite runs embedded within the Python process using a local file.
        No separate server process is needed - ideal for development and learning.
        
        Returns:
            bool: True if connection successful, False otherwise
        """
        try:
            from pathlib import Path
            
            logger.info("Connecting to Milvus Lite (embedded mode)...")
            
            # Create data directory for Milvus Lite
            data_dir = Path("./milvus_data")
            data_dir.mkdir(exist_ok=True)
            
            # Connect using embedded mode (local file URI)
            connections.connect(
                alias="default",
                uri=str(data_dir / "milvus.db")
            )
            
            logger.info("Connected successfully to embedded Milvus Lite")
            logger.info(f"Database file: {data_dir.absolute() / 'milvus.db'}")
            return True
            
        except MilvusException as e:
            logger.error(f"Failed to connect to Milvus: {e}")
            logger.info("Ensure milvus-lite is installed: uv pip install milvus-lite")
            return False
            
    def create_collection(self, vector_dim: int = 128) -> bool:
        """
        Create a collection with a defined schema.
        
        Schema Design:
            - id: Primary key (auto-generated)
            - text: Metadata field for storing text content
            - embedding: Vector field for similarity search
        
        Args:
            vector_dim: Dimension of the embedding vectors
            
        Returns:
            bool: True if collection created successfully
        """
        try:
            # Drop existing collection if present
            if utility.has_collection(self.collection_name):
                logger.info(f"Collection '{self.collection_name}' exists. Dropping it.")
                utility.drop_collection(self.collection_name)
            
            # Define schema fields
            fields = [
                FieldSchema(
                    name="id",
                    dtype=DataType.INT64,
                    is_primary=True,
                    auto_id=True,
                    description="Primary key (auto-generated)"
                ),
                FieldSchema(
                    name="text",
                    dtype=DataType.VARCHAR,
                    max_length=512,
                    description="Text content or metadata"
                ),
                FieldSchema(
                    name="embedding",
                    dtype=DataType.FLOAT_VECTOR,
                    dim=vector_dim,
                    description="Vector embedding for similarity search"
                )
            ]
            
            # Create schema
            schema = CollectionSchema(
                fields=fields,
                description="Basic collection for learning Milvus fundamentals"
            )
            
            # Create collection
            self.collection = Collection(
                name=self.collection_name,
                schema=schema
            )
            
            logger.info(f"Collection '{self.collection_name}' created successfully")
            logger.info(f"Vector dimension: {vector_dim}")
            return True
            
        except MilvusException as e:
            logger.error(f"Failed to create collection: {e}")
            return False
            
    def inspect_collection(self) -> None:
        """
        Display collection metadata and statistics.
        
        This method shows important collection properties that are
        useful for understanding and debugging your vector database.
        """
        if not self.collection:
            logger.warning("No collection available to inspect")
            return
            
        logger.info("=" * 60)
        logger.info("COLLECTION INFORMATION")
        logger.info("=" * 60)
        logger.info(f"Name: {self.collection.name}")
        logger.info(f"Description: {self.collection.description}")
        logger.info(f"Number of entities: {self.collection.num_entities}")
        logger.info(f"Primary field: {self.collection.primary_field.name}")
        
        # List all fields
        logger.info("\nSchema Fields:")
        for field in self.collection.schema.fields:
            field_type = field.dtype.name
            extra_info = ""
            if field.dtype == DataType.FLOAT_VECTOR:
                extra_info = f" (dim={field.params.get('dim', 'N/A')})"
            elif field.dtype == DataType.VARCHAR:
                extra_info = f" (max_length={field.params.get('max_length', 'N/A')})"
            
            logger.info(f"  - {field.name}: {field_type}{extra_info}")
        
        logger.info("=" * 60)
        
    def list_all_collections(self) -> None:
        """
        List all collections in the current Milvus instance.
        
        Useful for understanding what's stored in your database.
        """
        collections = utility.list_collections()
        logger.info(f"\nTotal collections in database: {len(collections)}")
        for coll in collections:
            logger.info(f"  - {coll}")
            
    def cleanup(self) -> None:
        """
        Clean up resources by dropping the collection.
        
        Important: Always clean up in development/learning environments
        to avoid accumulating test data.
        """
        if utility.has_collection(self.collection_name):
            utility.drop_collection(self.collection_name)
            logger.info(f"Dropped collection '{self.collection_name}'")
        else:
            logger.info("No collection to clean up")
            
    def disconnect(self) -> None:
        """
        Disconnect from Milvus.
        
        Best practice: Always disconnect when done to free resources.
        """
        try:
            connections.disconnect("default")
            logger.info("Disconnected from Milvus")
        except MilvusException as e:
            logger.warning(f"Error during disconnect: {e}")


def main():
    """
    Main execution flow demonstrating Milvus basics.
    
    Flow:
        1. Connect to Milvus Lite
        2. Create a collection with schema
        3. Inspect collection metadata
        4. List all collections
        5. Clean up and disconnect
    """
    logger.info("Starting Milvus Basic Example")
    logger.info("=" * 60)
    
    # Initialize example
    example = MilvusBasicExample(collection_name="hello_milvus")
    
    # Step 1: Connect
    if not example.connect():
        logger.error("Failed to connect. Exiting.")
        sys.exit(1)
    
    # Step 2: Create collection
    if not example.create_collection(vector_dim=128):
        logger.error("Failed to create collection. Exiting.")
        example.disconnect()
        sys.exit(1)
    
    # Step 3: Inspect collection
    example.inspect_collection()
    
    # Step 4: List all collections
    example.list_all_collections()
    
    # Step 5: Cleanup
    logger.info("\nCleaning up resources...")
    example.cleanup()
    example.disconnect()
    
    logger.info("=" * 60)
    logger.info("Example completed successfully")
    logger.info("\nKey Takeaways:")
    logger.info("  1. Milvus Lite allows in-process vector database")
    logger.info("  2. Collections require a well-defined schema")
    logger.info("  3. Schema includes scalar fields (metadata) and vector fields")
    logger.info("  4. Always manage connection lifecycle properly")
    logger.info("\nNext Steps:")
    logger.info("  - Study the schema design in create_collection()")
    logger.info("  - Modify vector_dim to match your embedding model")
    logger.info("  - Proceed to Module 2: Inserting and querying data")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("\nProgram interrupted by user")
        connections.disconnect("default")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        sys.exit(1)
