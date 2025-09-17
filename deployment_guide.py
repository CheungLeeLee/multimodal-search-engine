# Part 3: Multimodal Search Web Application
# Deployment Guide and Requirements

"""
INSTALLATION AND SETUP GUIDE
=============================

1. Install Required Dependencies
"""

# requirements.txt content:
requirements_txt = """
streamlit>=1.28.0
gradio>=4.0.0
torch>=2.0.0
torchvision>=0.15.0
transformers>=4.30.0
Pillow>=9.0.0
pandas>=1.5.0
numpy>=1.24.0
matplotlib>=3.6.0
tqdm>=4.64.0
"""

# Create requirements.txt
with open('requirements.txt', 'w') as f:
    f.write(requirements_txt)

print("Requirements file created!")

"""
2. Installation Commands
========================

Run these commands in your terminal:

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Alternative: Install manually
pip install streamlit gradio torch torchvision transformers pillow pandas numpy matplotlib tqdm

"""

"""
3. File Structure
=================

Your project directory should look like this:

multimodal_search_project/
├── part1_data_preprocessing.py      # Part 1 code
├── part2_search_implementation.py   # Part 2 code
├── part3_streamlit_app.py           # Streamlit web app
├── part3_gradio_app.py              # Gradio web app
├── requirements.txt                 # Dependencies
├── flickr8k_embeddings.pkl          # Generated from Part 1
├── text_embeddings.npy             # Generated from Part 1
├── image_embeddings.npy            # Generated from Part 1
├── metadata.csv                    # Generated from Part 1
└── README.md                       # Project documentation

"""

"""
4. Running the Applications
===========================

# Option 1: Run Streamlit App
streamlit run part3_streamlit_app.py

# Option 2: Run Gradio App
python part3_gradio_app.py

# The apps will open in your browser automatically
# Streamlit: Usually at http://localhost:8501
# Gradio: Usually at http://localhost:7860
"""

"""
5. Troubleshooting
==================

Common Issues and Solutions:

A) FileNotFoundError: flickr8k_embeddings.pkl not found
   Solution: Make sure you've run Parts 1 and 2 first to generate the embeddings

B) CUDA out of memory
   Solution: The code automatically falls back to CPU if CUDA isn't available

C) Model download issues
   Solution: Make sure you have internet connection for first-time model download

D) Package conflicts
   Solution: Use a virtual environment and install exact versions from requirements.txt
"""

"""
6. Performance Optimization Tips
=================================

- Use GPU if available for faster embedding generation
- Implement caching for frequently searched queries
- Consider using FAISS for faster similarity search with large datasets
- Precompute embeddings for common queries
"""

# Additional utility functions for deployment

def check_environment():
    """Check if environment is properly set up"""
    import sys
    
    print("Environment Check")
    print("=" * 50)
    print(f"Python version: {sys.version}")
    print(f"PyTorch available: {'Yes' if 'torch' in sys.modules else 'No'}")
    
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA device: {torch.cuda.get_device_name()}")
    except ImportError:
        print("PyTorch not installed!")
    
    try:
        import streamlit
        print(f"Streamlit version: {streamlit.__version__}")
    except ImportError:
        print("Streamlit not installed!")
    
    try:
        import gradio
        print(f"Gradio version: {gradio.__version__}")
    except ImportError:
        print("Gradio not installed!")
    
    # Check for required files
    required_files = ['flickr8k_embeddings.pkl']
    print(f"\nRequired Files Check:")
    for file in required_files:
        exists = os.path.exists(file)
        print(f"- {file}: {'✓ Found' if exists else '✗ Missing'}")
        if not exists:
            print(f"  Run Parts 1 and 2 to generate {file}")

def create_readme():
    """Create a comprehensive README file"""
    readme_content = """
# Multimodal Search Engine

A text-image search system built with OpenAI CLIP that enables bidirectional search between text descriptions and images.

## 🚀 Features

- **Text-to-Image Search**: Find images that match text descriptions
- **Image-to-Text Search**: Find text descriptions that match uploaded images
- **Web Interface**: User-friendly interface built with Streamlit and Gradio
- **Real-time Processing**: Fast similarity search using cosine similarity
- **Detailed Analytics**: Performance metrics and similarity analysis

## 🛠️ Technology Stack

- **Deep Learning**: PyTorch, Transformers (Hugging Face)
- **Model**: OpenAI CLIP ViT-B/32
- **Web Framework**: Streamlit / Gradio
- **Data Processing**: NumPy, Pandas
- **Visualization**: Matplotlib

## 📦 Installation

1. Clone or download the project files
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\\Scripts\\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🏃‍♂️ Quick Start

1. **Generate Embeddings** (Parts 1 & 2):
   ```bash
   python part1_data_preprocessing.py
   python part2_search_implementation.py
   ```

2. **Launch Web Application**:
   ```bash
   # Option 1: Streamlit
   streamlit run part3_streamlit_app.py
   
   # Option 2: Gradio
   python part3_gradio_app.py
   ```

3. **Open your browser** and start searching!

## 🔍 How It Works

1. **CLIP Model**: Uses OpenAI's CLIP to encode both text and images into a shared embedding space
2. **Similarity Search**: Computes cosine similarity between query and dataset embeddings
3. **Ranking**: Returns top-k most similar results ranked by similarity score

## 📊 Model Performance

- **Search Speed**: ~0.1-0.5 seconds per query
- **Accuracy**: Depends on dataset quality and query specificity
- **Scalability**: O(n) time complexity where n = number of images

## 🎯 Use Cases

- **Content Discovery**: Find images matching text descriptions
- **Reverse Image Search**: Find descriptions for unknown images  
- **Dataset Exploration**: Navigate large image-text datasets
- **AI Research**: Study multimodal embeddings and similarity

## 🤝 Contributing

This is an educational project demonstrating multimodal AI capabilities. Feel free to:
- Experiment with different CLIP models
- Add new search filters and features
- Improve the user interface
- Extend to other datasets

## 📚 Learn More

- [OpenAI CLIP Paper](https://arxiv.org/abs/2103.00020)
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Gradio Documentation](https://gradio.app/docs/)

## ⚠️ Notes

- This demo uses mock image embeddings for demonstration
- Replace with real image processing for production use
- Ensure you have rights to use any dataset
- Model downloads ~600MB on first run
"""
    
    with open('README.md', 'w') as f:
        f.write(readme_content)
    
    print("README.md created successfully!")

# Enhanced error handling and debugging utilities

def debug_dataset():
    """Debug dataset loading and structure"""
    try:
        with open('flickr8k_embeddings.pkl', 'rb') as f:
            dataset = pickle.load(f)
        
        print("Dataset Debug Information")
        print("=" * 50)
        print(f"Keys in dataset: {list(dataset.keys())}")
        print(f"Texts shape: {len(dataset['texts'])}")
        print(f"Image names shape: {len(dataset['image_names'])}")
        print(f"Text embeddings shape: {dataset['text_embeddings'].shape}")
        print(f"Image embeddings shape: {dataset['image_embeddings'].shape}")
        print(f"Unique images: {len(dataset['unique_images'])}")
        print(f"Unique image embeddings shape: {dataset['unique_image_embeddings'].shape}")
        
        # Check for any NaN or inf values
        text_has_nan = np.isnan(dataset['text_embeddings']).any()
        image_has_nan = np.isnan(dataset['image_embeddings']).any()
        
        print(f"Text embeddings have NaN: {text_has_nan}")
        print(f"Image embeddings have NaN: {image_has_nan}")
        
        return True
        
    except Exception as e:
        print(f"Error debugging dataset: {e}")
        return False

def test_search_functionality():
    """Test the search functions before deployment"""
    try:
        search_engine = MultimodalSearchEngine()
        
        print("Testing Search Functionality")
        print("=" * 50)
        
        # Test text search
        test_query = "dog playing in the park"
        results, plot = search_engine.search_images_by_text(test_query)
        print("✓ Text-to-image search working")
        
        # Test image search with a sample image
        sample_image = Image.new('RGB', (224, 224), color='blue')
        results, plot = search_engine.search_texts_by_image(sample_image)
        print("✓ Image-to-text search working")
        
        print("All functionality tests passed!")
        return True
        
    except Exception as e:
        print(f"✗ Error in functionality test: {e}")
        return False

# Deployment checklist

def deployment_checklist():
    """Run deployment checklist"""
    print("\nDeployment Checklist")
    print("=" * 50)
    
    checks = [
        ("Environment setup", check_environment),
        ("Dataset debug", debug_dataset),
        ("Search functionality", test_search_functionality),
        ("README creation", create_readme)
    ]
    
    all_passed = True
    
    for check_name, check_func in checks:
        try:
            if callable(check_func):
                result = check_func()
            else:
                result = check_func
            
            status = "✓ PASS" if result else "✗ FAIL"
            print(f"{check_name}: {status}")
            
            if not result:
                all_passed = False
                
        except Exception as e:
            print(f"{check_name}: ✗ ERROR - {e}")
            all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("🎉 All checks passed! Ready for deployment!")
        print("\nNext steps:")
        print("1. Run: streamlit run part3_streamlit_app.py")
        print("2. Or run: python part3_gradio_app.py")
        print("3. Open your browser and start searching!")
    else:
        print("⚠️ Some checks failed. Please resolve issues before deployment.")

if __name__ == "__main__":
    deployment_checklist()