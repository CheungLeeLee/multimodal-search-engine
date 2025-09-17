import streamlit as st
import os
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import torch
from transformers import CLIPProcessor, CLIPModel
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Multimodal Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling - Fixed color contrast issues
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #1f77b4;
    text-align: center;
    margin-bottom: 2rem;
}
.sub-header {
    font-size: 1.5rem;
    color: #ff7f0e;
    margin-top: 2rem;
    margin-bottom: 1rem;
}
.similarity-score {
    background-color: #f0f2f6;
    padding: 0.5rem;
    border-radius: 0.5rem;
    margin: 0.5rem 0;
    color: #333333; /* Added for better contrast */
}
.tech-info {
    background-color: #e8f4fd;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 4px solid #1f77b4;
    color: #333333; /* Added for better contrast */
}
.tech-info h3 {
    color: #1f77b4;
}
.tech-info ul {
    color: #333333; /* Added for better contrast */
}
.tech-info p {
    color: #333333; /* Added for better contrast */
}
.footer {
    text-align: center; 
    color: #666; 
    font-size: 0.8rem;
}
.footer a {
    color: #1f77b4;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_data():
    """Load CLIP model and preprocessed dataset"""
    try:
        # Try different possible locations for the embeddings file
        possible_paths = [
            'flickr8k_embeddings.pkl',
            './flickr8k_embeddings.pkl',
            r'C:\Users\Admin\Documents\Search Engine\flickr8k_embeddings.pkl'
        ]
        
        dataset = None
        for path in possible_paths:
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    dataset = pickle.load(f)
                st.success(f"Dataset loaded from: {path}")
                break
        
        if dataset is None:
            st.error("Dataset file 'flickr8k_embeddings.pkl' not found! Please run Parts 1 and 2 first.")
            return None, None, None, None, None
        
        # Set device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load CLIP model
        model_name = dataset['model_info']['model_name']
        model = CLIPModel.from_pretrained(model_name)
        processor = CLIPProcessor.from_pretrained(model_name)
        model = model.to(device)
        model.eval()
        
        # Define images path
        images_path = r"C:\Users\Admin\Documents\Search Engine\Flickr8k\Images"
        
        return model, processor, dataset, device, images_path
        
    except Exception as e:
        st.error(f"Error loading model or data: {e}")
        return None, None, None, None, None

def load_real_image(image_name, images_path):
    """Load a real image from the dataset"""
    try:
        image_path = os.path.join(images_path, image_name)
        if os.path.exists(image_path):
            return Image.open(image_path).convert('RGB')
        else:
            # Create placeholder if image not found
            placeholder = Image.new('RGB', (300, 200), color=(200, 200, 200))
            draw = ImageDraw.Draw(placeholder)
            try:
                font = ImageFont.truetype("arial.ttf", 16)
            except:
                font = ImageFont.load_default()
            draw.text((10, 90), f"Image not found:\n{image_name}", fill=(50, 50, 50), font=font)
            return placeholder
    except Exception as e:
        st.error(f"Error loading image {image_name}: {e}")
        # Return error placeholder
        placeholder = Image.new('RGB', (300, 200), color=(255, 200, 200))
        draw = ImageDraw.Draw(placeholder)
        try:
            font = ImageFont.load_default()
        except:
            font = None
        if font:
            draw.text((10, 90), f"Error loading:\n{image_name}", fill=(100, 0, 0), font=font)
        return placeholder

def embed_text_query(query_text, model, processor, device):
    """Embed a text query using CLIP"""
    with torch.no_grad():
        inputs = processor(text=[query_text], return_tensors="pt", 
                         padding=True, truncation=True, max_length=77)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        text_features = model.get_text_features(**inputs)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features.cpu().numpy()[0]

def embed_image_query(image, model, processor, device):
    """Embed an image query using CLIP"""
    with torch.no_grad():
        inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        image_features = model.get_image_features(**inputs)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy()[0]

def compute_cosine_similarity(query_embedding, embeddings_matrix):
    """Compute cosine similarity between query and embeddings"""
    similarities = np.dot(embeddings_matrix, query_embedding)
    return similarities

def search_images_by_text(query_text, model, processor, dataset, device, top_k=5):
    """Search for images using text query"""
    # Embed the query
    query_embedding = embed_text_query(query_text, model, processor, device)
    
    # Calculate similarities with all unique images
    similarities = compute_cosine_similarity(query_embedding, dataset['unique_image_embeddings'])
    
    # Get top-k results
    top_indices = np.argsort(similarities)[::-1][:top_k]
    top_similarities = similarities[top_indices]
    
    # Collect results
    results = {
        'query': query_text,
        'top_indices': top_indices,
        'top_similarities': top_similarities,
        'top_images': [dataset['unique_images'][idx] for idx in top_indices],
        'top_captions': []
    }
    
    # Find captions for each top image
    for img_name in results['top_images']:
        img_captions = [dataset['texts'][i] for i, name in enumerate(dataset['image_names']) 
                       if name == img_name]
        results['top_captions'].append(img_captions)
    
    return results

def search_texts_by_image(image, model, processor, dataset, device, top_k=5):
    """Search for text descriptions using image query"""
    # Embed the image
    query_embedding = embed_image_query(image, model, processor, device)
    
    # Calculate similarities with all text embeddings
    similarities = compute_cosine_similarity(query_embedding, dataset['text_embeddings'])
    
    # Get top-k results
    top_indices = np.argsort(similarities)[::-1][:top_k]
    top_similarities = similarities[top_indices]
    
    # Collect results
    results = {
        'query_type': 'image',
        'top_indices': top_indices,
        'top_similarities': top_similarities,
        'top_texts': [dataset['texts'][idx] for idx in top_indices],
        'top_images': [dataset['image_names'][idx] for idx in top_indices]
    }
    
    return results

def display_text_to_image_results(results, images_path):
    """Display text-to-image search results with REAL images"""
    st.markdown(f"<div class='sub-header'>🔍 Search Results for: '{results['query']}'</div>", 
                unsafe_allow_html=True)
    
    for idx, (img_name, similarity, captions) in enumerate(zip(
        results['top_images'], 
        results['top_similarities'], 
        results['top_captions']
    )):
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown(f"<div class='similarity-score'><strong>Rank #{idx+1}</strong><br>"
                       f"Similarity: {similarity:.4f}</div>", unsafe_allow_html=True)
            
            # Load and display REAL image
            real_image = load_real_image(img_name, images_path)
            # Fixed: Replaced use_column_width with use_container_width
            st.image(real_image, caption=f"Image: {img_name}", use_container_width=True)
        
        with col2:
            st.markdown(f"**Image:** `{img_name}`")
            st.markdown("**Associated Captions:**")
            for i, caption in enumerate(captions):
                st.markdown(f"{i+1}. {caption}")
            st.markdown("---")

def display_image_to_text_results(results, uploaded_image):
    """Display image-to-text search results"""
    st.markdown(f"<div class='sub-header'>🔍 Most Similar Text Descriptions</div>", 
                unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("**Query Image:**")
        # Fixed: Replaced use_column_width with use_container_width
        st.image(uploaded_image, caption="Uploaded Image", use_container_width=True)
    
    with col2:
        st.markdown("**Similar Text Descriptions:**")
        for idx, (text, similarity, img_name) in enumerate(zip(
            results['top_texts'], 
            results['top_similarities'],
            results['top_images']
        )):
            st.markdown(f"<div class='similarity-score'>"
                       f"<strong>#{idx+1}</strong> (Similarity: {similarity:.4f})<br>"
                       f"{text}<br>"
                       f"<small>From: {img_name}</small></div>", 
                       unsafe_allow_html=True)

def main():
    """Main application function"""
    # Header
    st.markdown("<h1 class='main-header'>🔍 Multimodal Search Engine</h1>", 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div class='tech-info'>
    <h3>🤖 About This Application</h3>
    <p>This multimodal search engine uses <strong>CLIP (Contrastive Language-Image Pre-training)</strong> 
    to enable seamless search between text and images. The system can:</p>
    <ul>
    <li><strong>Text-to-Image Search:</strong> Find relevant images based on text descriptions</li>
    <li><strong>Image-to-Text Search:</strong> Find relevant text descriptions based on uploaded images</li>
    </ul>
    <p><strong>Technology Stack:</strong> PyTorch, Transformers (Hugging Face), CLIP, Streamlit, NumPy</p>
    <p><strong>Model:</strong> OpenAI CLIP ViT-B/32 - A neural network trained on 400M image-text pairs</p>
    <p><strong>Dataset:</strong> Flickr8k - 8,000 images with 5 captions each, processed using real image embeddings</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load model and data
    model, processor, dataset, device, images_path = load_model_and_data()
    
    if model is None:
        st.stop()
    
    # Sidebar with dataset info
    with st.sidebar:
        st.header("📊 Dataset Information")
        st.write(f"**Total Images:** {len(dataset['unique_images'])}")
        st.write(f"**Total Captions:** {len(dataset['texts'])}")
        st.write(f"**Embedding Dimension:** {dataset['model_info']['embedding_dim']}")
        st.write(f"**Device:** {device}")
        st.write(f"**Model:** {dataset['model_info']['model_name']}")
        
        # Check if using real data
        if len(dataset['unique_images']) > 100:  # Real dataset should have thousands
            st.success("✓ Using real Flickr8k dataset")
        else:
            st.warning("⚠️ Using sample data")
        
        st.header("⚙️ Search Settings")
        top_k = st.slider("Number of results to show:", 1, 10, 5)
        
        st.header("📝 Instructions")
        st.markdown("""
        1. **Text Search:** Enter a description to find matching images
        2. **Image Search:** Upload an image to find similar descriptions
        3. Results are ranked by similarity score (higher = more similar)
        """)
    
    # Main content area with tabs
    tab1, tab2 = st.tabs(["📝 Text-to-Image Search", "🖼️ Image-to-Text Search"])
    
    with tab1:
        st.markdown("### Enter a text description to find similar images:")
        
        # Text input
        text_query = st.text_input(
            "Search Query:",
            placeholder="e.g., 'dog playing in the park', 'beautiful sunset over water'",
            help="Enter any description and the system will find visually similar images"
        )
        
        # Example queries
        st.markdown("**Quick Examples:**")
        example_queries = [
            "dog playing fetch",
            "beautiful sunset over water", 
            "children playing outdoors",
            "mountain hiking trail",
            "colorful flowers in garden"
        ]
        
        cols = st.columns(len(example_queries))
        for i, query in enumerate(example_queries):
            with cols[i]:
                if st.button(query, key=f"example_{i}"):
                    st.session_state.text_query = query
        
        # Use session state for text query
        if 'text_query' in st.session_state:
            text_query = st.session_state.text_query
        
        # Search button and results
        if st.button("🔍 Search Images", type="primary"):
            if text_query:
                with st.spinner("Searching for similar images..."):
                    try:
                        results = search_images_by_text(
                            text_query, model, processor, dataset, device, top_k
                        )
                        display_text_to_image_results(results, images_path)
                    except Exception as e:
                        st.error(f"Error during search: {e}")
            else:
                st.warning("Please enter a search query!")
    
    with tab2:
        st.markdown("### Upload an image to find similar text descriptions:")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
            help="Upload any image to find similar text descriptions from the dataset"
        )
        
        if uploaded_file is not None:
            try:
                # Load and display the image
                image = Image.open(uploaded_file).convert('RGB')
                
                # Search button
                if st.button("🔍 Find Similar Descriptions", type="primary"):
                    with st.spinner("Analyzing image and finding similar descriptions..."):
                        try:
                            results = search_texts_by_image(
                                image, model, processor, dataset, device, top_k
                            )
                            display_image_to_text_results(results, image)
                        except Exception as e:
                            st.error(f"Error during image analysis: {e}")
                            
            except Exception as e:
                st.error(f"Error loading image: {e}")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div class='footer'>
    Built with ❤️ using Streamlit and OpenAI CLIP | 
    For educational purposes | 
    <a href='https://openai.com/research/clip'>Learn more about CLIP</a>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()