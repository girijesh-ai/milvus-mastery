"""
Milvus Lite Setup - Simplified Approach
========================================

For local development, Milvus Lite can run embedded within your Python process.
This script verifies installation and provides guidance.

Note: For learning purposes, we'll use pymilvus directly with a local URI.
No separate server process is needed.
"""

import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def verify_installation():
    """
    Verify that all required packages are installed.
    
    Returns:
        bool: True if all packages are available
    """
    packages = {
        'pymilvus': None,
        'sentence_transformers': None,
        'milvus_lite': None
    }
    
    logger.info("Verifying package installation...")
    
    for package in packages.keys():
        try:
            if package == 'pymilvus':
                import pymilvus
                packages[package] = pymilvus.__version__
            elif package == 'sentence_transformers':
                import sentence_transformers
                packages[package] = sentence_transformers.__version__
            elif package == 'milvus_lite':
                import milvus_lite
                packages[package] = 'installed'
        except ImportError:
            logger.error(f"Package '{package}' not found")
            packages[package] = None
    
    # Report results
    all_installed = True
    for package, version in packages.items():
        if version:
            logger.info(f"  {package}: {version}")
        else:
            logger.error(f"  {package}: NOT INSTALLED")
            all_installed = False
    
    return all_installed


def test_milvus_connection():
    """
    Test connection to Milvus using embedded mode.
    
    Returns:
        bool: True if connection successful
    """
    try:
        from pymilvus import connections, utility
        
        logger.info("\nTesting Milvus connection (embedded mode)...")
        
        # For Milvus Lite, we use a local file URI
        # This creates an embedded database in the specified directory
        data_dir = Path("./milvus_data")
        data_dir.mkdir(exist_ok=True)
        
        # Connect using Milvus Lite (embedded)
        connections.connect(
            alias="default",
            uri=str(data_dir / "milvus.db")  # Embedded mode
        )
        
        logger.info("Connected successfully (embedded mode)")
        logger.info(f"Database location: {data_dir.absolute()}")
        
        # Test by listing collections
        collections = utility.list_collections()
        logger.info(f"Existing collections: {len(collections)}")
        
        # Disconnect
        connections.disconnect("default")
        logger.info("Disconnected successfully")
        
        return True
        
    except Exception as e:
        logger.error(f"Connection test failed: {e}")
        return False


def main():
    """
    Verify Milvus Lite setup.
    """
    logger.info("=" * 70)
    logger.info("MILVUS LITE SETUP VERIFICATION")
    logger.info("=" * 70)
    
    # Step 1: Verify packages
    if not verify_installation():
        logger.error("\nSome packages are missing. Install with:")
        logger.info("  uv pip install -r requirements.txt")
        sys.exit(1)
    
    # Step 2: Test connection
    if not test_milvus_connection():
        logger.error("\nConnection test failed")
        sys.exit(1)
    
    logger.info("\n" + "=" * 70)
    logger.info("SETUP COMPLETE")
    logger.info("=" * 70)
    logger.info("\nMilvus Lite is ready!")
    logger.info("\nKey Points:")
    logger.info("  - Milvus Lite runs embedded (no separate server needed)")
    logger.info("  - Data stored in: ./milvus_data/")
    logger.info("  - Ready for learning and development")
    logger.info("\nNext Steps:")
    logger.info("  python module_01_basics/01_hello_milvus.py")
    logger.info("  python module_09_filtering/01_enterprise_style_filtering.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("\nSetup interrupted")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Setup failed: {e}", exc_info=True)
        sys.exit(1)
