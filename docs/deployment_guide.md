# Deployment Guide

## Installation and Setup Guide

### 1. Install Required Dependencies

```bash
pip install -r requirements.txt
```

### 2. Installation Commands

Run these commands in your terminal:

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. File Structure

Your project directory should look like this:

```
multimodal_search_project/
├── src/                            # Source code
│   ├── data_preprocessing.py       # Part 1: Data preprocessing
│   ├── search_engine.py            # Part 2: Search algorithms
│   └── utils.py                    # Utility functions
├── apps/                           # Web applications
│   ├── streamlit_app.py           # Streamlit web app
│   └── gradio_app.py              # Gradio web app
├── notebooks/                      # Jupyter notebooks
├── examples/                       # Example queries
├── docs/                          # Documentation
├── requirements.txt               # Dependencies
└── README.md                      # Project documentation
```

### 4. Running the Applications

```bash
# Option 1: Run Streamlit App
streamlit run apps/streamlit_app.py

# Option 2: Run Gradio App
python apps/gradio_app.py

# The apps will open in your browser automatically
# Streamlit: Usually at http://localhost:8501
# Gradio: Usually at http://localhost:7860
```

### 5. Troubleshooting

Common Issues and Solutions:

**A) FileNotFoundError: flickr8k_embeddings.pkl not found**
- Solution: Make sure you've run data preprocessing first

**B) CUDA out of memory**
- Solution: The code automatically falls back to CPU if CUDA isn't available

**C) Model download issues**
- Solution: Make sure you have internet connection for first-time model download

**D) Package conflicts**
- Solution: Use a virtual environment and install exact versions from requirements.txt

### 6. Performance Optimization Tips

- Use GPU if available for faster embedding generation
- Implement caching for frequently searched queries
- Consider using FAISS for faster similarity search with large datasets
- Precompute embeddings for common queries

### 7. Docker Deployment

```bash
# Build Docker image
docker build -t multimodal-search .

# Run container
docker run -p 8501:8501 multimodal-search
```

### 8. Cloud Deployment

- **Heroku**: Compatible with Heroku's Python buildpack
- **AWS**: Can be deployed on EC2 or Lambda
- **Google Cloud**: Compatible with Cloud Run
- **Streamlit Cloud**: Direct deployment from GitHub

### 9. Environment Variables

Set these environment variables for production:

```bash
export PYTHONPATH="${PYTHONPATH}:/path/to/project/src"
export DATASET_PATH="/path/to/flickr8k"
export MODEL_CACHE_DIR="/path/to/model/cache"
```
