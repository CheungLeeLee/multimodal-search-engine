# 📁 Project Structure Overview

This document provides a detailed overview of the Multimodal Search Engine project structure and file organization.

## 🗂️ Directory Structure

```
multimodal-search-engine/
├── 📄 README.md                    # Main project documentation
├── 📄 LICENSE                      # MIT License
├── 📄 requirements.txt             # Python dependencies
├── 📄 .gitignore                   # Git ignore rules
├── 📄 DEMO_INSTRUCTIONS.md         # Demo setup and presentation guide
├── 📄 PROJECT_STRUCTURE.md         # This file
│
├── 📓 Jupyter Notebooks/
│   ├── part1.ipynb                 # Data preprocessing and embedding generation
│   ├── part2.ipynb                 # Search functionality implementation
│   └── part3.ipynb                 # Web application documentation
│
├── 🐍 Python Applications/
│   ├── part3_streamlit_app.py      # Streamlit web application
│   └── part3_gradio_app.py         # Gradio web application
│
├── 📊 Generated Data Files/
│   ├── flickr8k_embeddings.pkl     # Complete dataset with embeddings
│   ├── text_embeddings.npy         # Text embeddings array
│   ├── image_embeddings.npy        # Image embeddings array
│   └── metadata.csv                # Dataset metadata
│
└── 📁 Dataset/
    └── Flickr8k/                   # Flickr8k dataset (8,091 images)
        ├── Images/                 # Image files directory
        │   ├── 1000268201_693b08cb0e.jpg
        │   ├── 1001773457_577c3a7d70.jpg
        │   └── ... (8,091 total images)
        └── captions.txt/           # Caption files directory
            └── captions.txt        # Main caption file
```

## 📋 File Descriptions

### Core Documentation
- **README.md**: Main project documentation with setup instructions, features, and usage
- **LICENSE**: MIT License for open-source distribution
- **requirements.txt**: Python package dependencies with version specifications
- **.gitignore**: Git ignore rules to exclude unnecessary files from version control
- **DEMO_INSTRUCTIONS.md**: Comprehensive guide for setting up and presenting the project
- **PROJECT_STRUCTURE.md**: This file explaining the project organization

### Jupyter Notebooks
- **part1.ipynb**: 
  - Data preprocessing and cleaning
  - CLIP model loading and initialization
  - Embedding generation for images and text
  - Dataset verification and statistics
  - Saves precomputed embeddings for fast retrieval

- **part2.ipynb**:
  - Search algorithm implementation
  - Text-to-image search functionality
  - Image-to-text search functionality
  - Similarity computation and ranking
  - Performance analysis and metrics
  - Interactive search testing

- **part3.ipynb**:
  - Web application documentation
  - UI/UX design considerations
  - Technical implementation details
  - Demo screenshots and examples

### Python Applications
- **part3_streamlit_app.py**:
  - Streamlit-based web interface
  - Real-time search functionality
  - Interactive UI components
  - Image display and result visualization
  - Error handling and user feedback

- **part3_gradio_app.py**:
  - Gradio-based web interface
  - Alternative UI implementation
  - Visualization capabilities
  - Interactive widgets and controls

### Generated Data Files
- **flickr8k_embeddings.pkl**: Complete dataset with all embeddings and metadata
- **text_embeddings.npy**: NumPy array of text embeddings (40,443 × 512)
- **image_embeddings.npy**: NumPy array of image embeddings (8,091 × 512)
- **metadata.csv**: CSV file with text-image mappings and metadata

### Dataset Structure
- **Flickr8k/Images/**: Contains 8,091 JPEG images from the Flickr8k dataset
- **Flickr8k/captions.txt/captions.txt**: Contains 40,443 captions (5 per image)

## 🔄 Workflow Overview

### 1. Data Preparation (part1.ipynb)
```
Raw Dataset → Data Cleaning → Model Loading → Embedding Generation → Save Files
```

### 2. Search Implementation (part2.ipynb)
```
Load Embeddings → Implement Search Functions → Test Algorithms → Performance Analysis
```

### 3. Web Application (part3_*.py)
```
Load Precomputed Data → Create UI → Implement Search Interface → Deploy
```

## 🚀 Getting Started

1. **Clone Repository**: `git clone <repository-url>`
2. **Install Dependencies**: `pip install -r requirements.txt`
3. **Download Dataset**: Place Flickr8k dataset in correct directory
4. **Generate Embeddings**: Run `part1.ipynb`
5. **Test Search**: Run `part2.ipynb`
6. **Launch App**: Run `part3_streamlit_app.py` or `part3_gradio_app.py`

## 📊 Data Flow

```
Input Query → Embedding Generation → Similarity Computation → Ranking → Results Display
     ↓
[Text/Image] → [CLIP Model] → [Cosine Similarity] → [Top-K Selection] → [UI Display]
```

## 🛠️ Development Notes

### Key Dependencies
- **PyTorch**: Deep learning framework for CLIP model
- **Transformers**: Hugging Face library for model loading
- **Streamlit/Gradio**: Web application frameworks
- **NumPy/Pandas**: Data processing and manipulation
- **PIL**: Image processing and loading

### Performance Considerations
- **Memory Usage**: ~8GB RAM recommended for full dataset
- **Processing Time**: 10-15 minutes for initial embedding generation
- **Search Speed**: ~21 queries/second on CPU
- **Storage**: ~2GB for all generated files

### File Sizes
- **flickr8k_embeddings.pkl**: ~1.5GB
- **text_embeddings.npy**: ~200MB
- **image_embeddings.npy**: ~40MB
- **metadata.csv**: ~50MB
- **Flickr8k dataset**: ~1GB

## 🔧 Customization Options

### Adding New Features
1. **New Search Types**: Add to search functions in part2.ipynb
2. **UI Improvements**: Modify Streamlit/Gradio apps
3. **Performance Optimization**: Implement caching or model quantization
4. **Additional Datasets**: Extend data loading functions

### Configuration
- **Model Selection**: Change CLIP model variant in part1.ipynb
- **Search Parameters**: Adjust top-k results, similarity thresholds
- **UI Settings**: Modify Streamlit/Gradio configuration
- **Performance**: Tune batch sizes and processing parameters

---

This structure provides a clean, organized, and professional project layout suitable for GitHub portfolio presentation and collaborative development.
