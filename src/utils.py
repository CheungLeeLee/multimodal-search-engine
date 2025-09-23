"""
Utility functions for the Multimodal Search Engine
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

def create_mock_image_with_text(image_name, size=(300, 200)):
    """
    Create a mock image with the filename as text
    (For demonstration when actual images are not available)
    """
    img = Image.new('RGB', size, color='lightgray')
    draw = ImageDraw.Draw(img)
    
    # Try to use a better font, fall back to default if not available
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = ImageFont.load_default()
    
    # Draw the filename
    text = os.path.splitext(image_name)[0]  # Remove extension
    
    # Calculate text position (centered)
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    x = (size[0] - text_width) // 2
    y = (size[1] - text_height) // 2
    
    draw.text((x, y), text, fill='black', font=font)
    
    return img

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
        print(f"Error loading image {image_name}: {e}")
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

def create_similarity_plot(similarities, query, plot_type='bar'):
    """
    Create a similarity plot for search results.
    
    Args:
        similarities (np.array): Similarity scores
        query (str): Search query
        plot_type (str): Type of plot ('bar' or 'horizontal')
    
    Returns:
        matplotlib.figure: The plot figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    if plot_type == 'bar':
        ax.bar(range(len(similarities)), similarities, color='skyblue', alpha=0.7)
        ax.set_xlabel('Rank')
        ax.set_ylabel('Similarity Score')
        ax.set_title(f'Top {len(similarities)} Search Results for: "{query}"')
        ax.set_xticks(range(len(similarities)))
        ax.set_xticklabels([f'#{i+1}' for i in range(len(similarities))])
        
        # Add value labels on bars
        for i, v in enumerate(similarities):
            ax.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    elif plot_type == 'horizontal':
        ax.barh(range(len(similarities)), similarities, color='lightcoral', alpha=0.7)
        ax.set_ylabel('Rank')
        ax.set_xlabel('Similarity Score')
        ax.set_title(f'Top {len(similarities)} Text Matches for Uploaded Image')
        ax.set_yticks(range(len(similarities)))
        ax.set_yticklabels([f'#{i+1}' for i in range(len(similarities))])
        
        # Add value labels on bars
        for i, v in enumerate(similarities):
            ax.text(v + 0.01, i, f'{v:.3f}', ha='left', va='center')
        
        ax.invert_yaxis()  # Invert y-axis to show #1 at top
    
    plt.tight_layout()
    return fig

def format_search_results(results, max_captions=3):
    """
    Format search results into a readable string.
    
    Args:
        results (dict): Search results from search engine
        max_captions (int): Maximum number of captions to show per image
    
    Returns:
        str: Formatted results string
    """
    if 'query' in results:
        # Text-to-image search results
        query = results['query']
        results_text = f"🔍 Search Results for: '{query}'\n\n"
        
        for idx, (img_name, similarity, captions) in enumerate(zip(
            results['top_images'], 
            results['top_similarities'], 
            results['top_captions']
        )):
            results_text += f"#{idx+1}. {img_name} (Similarity: {similarity:.4f})\n"
            results_text += "Associated Captions:\n"
            for i, caption in enumerate(captions[:max_captions]):
                results_text += f"  • {caption}\n"
            results_text += "\n"
    
    else:
        # Image-to-text search results
        results_text = f"🔍 Most Similar Text Descriptions:\n\n"
        
        for idx, (text, similarity, img_name) in enumerate(zip(
            results['top_texts'], 
            results['top_similarities'],
            results['top_images']
        )):
            results_text += f"#{idx+1}. (Similarity: {similarity:.4f})\n"
            results_text += f"Description: {text}\n"
            results_text += f"From image: {img_name}\n\n"
    
    return results_text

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
            print(f"  Run data preprocessing to generate {file}")

def debug_dataset(dataset_file='flickr8k_embeddings.pkl'):
    """Debug dataset loading and structure"""
    try:
        import pickle
        with open(dataset_file, 'rb') as f:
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
