# Quick Start Guide - Milvus Practice

## 🚀 Getting Started in 5 Minutes

### Step 1: Set Up Environment

**Using `uv` (Recommended - 10-100x faster):**
```bash
# Navigate to practice directory
cd milvus-practice

# Install uv if needed (one-time setup)
# curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment with uv
uv venv

# Activate virtual environment
source .venv/bin/activate  # macOS/Linux

# Install dependencies (FAST!)
uv pip install -r requirements.txt
```

**Using pip (Traditional method):**
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Start Milvus Lite

**Option A: Let the scripts handle it** (Recommended)
```bash
# Just run the examples - they'll use Milvus Lite automatically
python module_01_basics/01_hello_milvus.py
```

**Option B: Manual server**
```bash
# Start Milvus Lite server in background
python -m milvus_lite.server &

# Run examples
python module_01_basics/01_hello_milvus.py
```

### Step 3: Run Your First Example

```bash
python module_01_basics/01_hello_milvus.py
```

**Expected output:**
```
🚀 Hello Milvus - Your First Vector Database!
📡 Connecting to Milvus...
✅ Connected successfully!
📦 Creating a collection...
✅ Collection 'hello_milvus' created successfully!
...
```

---

## 📚 Learning Path

### **Day 1-2: Fundamentals** (8-10 hours)
```bash
# Module 1: Basics
python module_01_basics/01_hello_milvus.py

# Module 2: Collections (to be created)
# Module 3: Data Types (to be created)
# Module 4: CRUD Operations (to be created)
```

### **Day 3-5: Vector Operations** (12-15 hours)
```bash
# Module 5: Embeddings (to be created)
# Module 6: Similarity Search (to be created)
# Module 7: Index Types (to be created)
# Module 8: Search Tuning (to be created)
```

### **Day 6-8: Advanced Features** (12-15 hours)
```bash
# Module 9: Advanced Filtering (READY!)
python module_09_filtering/01_enterprise_style_filtering.py
# This demonstrates production-style access control
```

### **Day 9-12: Final Project** (20-24 hours)
Build a production-ready retrieval system!

---

## 🎯 Module Status

| Module | Topic | Status | Priority |
|--------|-------|--------|----------|
| M1 | Basics | ✅ Ready | Start here |
| M2 | Collections | 📝 To create | High |
| M3 | Data Types | 📝 To create | High |
| M4 | CRUD | 📝 To create | High |
| M5 | Embeddings | 📝 To create | Medium |
| M6 | Similarity Search | 📝 To create | Medium |
| M7 | Index Types | 📝 To create | Medium |
| M8 | Search Tuning | 📝 To create | Medium |
| M9 | **Filtering** | ✅ Ready | **Critical** |
| M10-16 | Production | 📝 To create | Advanced |

---

## 🔧 Environment Variables

Copy and configure:
```bash
cp .env.example .env
```

Default settings work for local development!

---

## 💡 Tips for Success

1. **Start Small**: Begin with Module 1, don't skip ahead
2. **Type Code**: Don't copy-paste, type to learn better
3. **Experiment**: Modify examples, break things, fix them
4. **Read Errors**: Milvus errors are informative
5. **Use README**: Each module has detailed explanations

---

## 🆘 Common Issues

### "Connection refused"
```bash
# Solution: Start Milvus Lite
python -m milvus_lite.server
```

### "Module not found: sentence_transformers"
```bash
# Solution: Install dependencies
pip install -r requirements.txt
```

### "CUDA not available" warning
```
This is normal! CPU is fine for learning.
Sentence transformers will use CPU automatically.
```

---

## 📖 What to Focus On

### **For Production-style Implementation:**
1. ✅ **Module 9** - Access control filtering (highest priority)
2. Module 5 - Embedding generation
3. Module 6 - Similarity search
4. Module 7 - IVF index (used in production)
5. Final Project - Complete retrieval system

### **Key Concepts:**
- `can_read_user_criteria` filtering
- `ARRAY_CONTAINS` for location filtering
- COSINE similarity
- nprobe=3 tuning
- Result preprocessing (group by article_number)

---

## 🎓 Next Steps

After completing the modules:
- Review production code examples
- Experiment and iterate!

**Happy Learning! 🚀**
