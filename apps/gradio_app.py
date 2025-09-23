"""
Gradio Web Application for Multimodal Search Engine
Part 3: Web Interface Implementation

This module provides a web interface for the multimodal search engine using Gradio.
"""

import gradio as gr
import os
import sys
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import torch
from transformers import CLIPProcessor, CLIPModel
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from search_engine import MultimodalSearchEngine
from utils import create_similarity_plot, format_search_results

class GradioMultimodalSearchEngine:
    """Gradio wrapper for the multimodal search engine."""
    
    def __init__(self, dataset_file='flickr8k_embeddings.pkl'):
        """Initialize the Gradio search engine."""
        self.dataset_file = dataset_file
        self.search_engine = None
        self.load_search_engine()
    
    def load_search_engine(self):
        """Load the multimodal search engine."""
        try:
            # Try different possible locations for the embeddings file
            possible_paths = [
                'flickr8k_embeddings.pkl',
                './flickr8k_embeddings.pkl',
                '../flickr8k_embeddings.pkl',
                r'C:\Users\Admin\Documents\Search Engine\flickr8k_embeddings.pkl'
            ]
            
            dataset_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    dataset_path = path
                    print(f"Dataset found at: {path}")
                    break
            
            if dataset_path is None:
                raise FileNotFoundError("Dataset file 'flickr8k_embeddings.pkl' not found!")
            
            # Initialize search engine
            self.search_engine = MultimodalSearchEngine(dataset_path)
            print("Search engine loaded successfully!")
            
        except Exception as e:
            print(f"Error loading search engine: {e}")
            raise
    
    def search_images_by_text(self, query_text, top_k=5):
        """Search for images using text query with Gradio interface."""
        if not query_text or not query_text.strip():
            return "Please enter a search query!", None
        
        try:
            # Perform search
            results = self.search_engine.search_images_by_text(query_text, top_k)
            
            # Format results
            results_text = format_search_results(results)
            
            # Create similarity plot
            plot = create_similarity_plot(results['top_similarities'], query_text, 'bar')
            
            return results_text, plot
            
        except Exception as e:
            return f"Error during search: {e}", None
    
    def search_texts_by_image(self, image, top_k=5):
        """Search for text descriptions using image query with Gradio interface."""
        if image is None:
            return "Please upload an image!", None
        
        try:
            # Convert to PIL Image if needed
            if not isinstance(image, Image.Image):
                image = Image.fromarray(image).convert('RGB')
            
            # Perform search
            results = self.search_engine.search_texts_by_image(image, top_k)
            
            # Format results
            results_text = format_search_results(results)
            
            # Create similarity plot
            plot = create_similarity_plot(results['top_similarities'], "Uploaded Image", 'horizontal')
            
            return results_text, plot
            
        except Exception as e:
            return f"Error during image analysis: {e}", None

def create_gradio_app():
    """Create and configure the Gradio application."""
    
    # Initialize search engine
    try:
        search_engine = GradioMultimodalSearchEngine()
    except Exception as e:
        print(f"Failed to initialize search engine: {e}")
        return None
    
    # Custom CSS
    custom_css = """
    .gradio-container {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .gr-button-primary {
        background-color: #1f77b4 !important;
        border-color: #1f77b4 !important;
    }
    .gr-box {
        border-radius: 8px;
        border: 1px solid #e0e0e0;
    }
    """
    
    # Create the interface
    with gr.Blocks(css=custom_css, title="Multimodal Search Engine", theme=gr.themes.Soft()) as demo:
        
        # Header
        gr.Markdown("""
        # 🔍 Multimodal Search Engine
        
        ### Powered by OpenAI CLIP
        
        This application uses **CLIP (Contrastive Language-Image Pre-training)** to enable seamless search between text and images.
        
        **Features:**
        - 📝 **Text-to-Image Search:** Find relevant images based on text descriptions
        - 🖼️ **Image-to-Text Search:** Find relevant text descriptions based on uploaded images
        
        **Technology Stack:** PyTorch, Transformers (Hugging Face), CLIP, Gradio, NumPy
        """)
        
        # Dataset Information
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown(f"""
                ### 📊 Dataset Information
                - **Total Images:** {len(search_engine.search_engine.dataset['unique_images'])}
                - **Total Captions:** {len(search_engine.search_engine.dataset['texts'])}
                - **Embedding Dimension:** {search_engine.search_engine.dataset['model_info']['embedding_dim']}
                - **Device:** {search_engine.search_engine.device}
                - **Model:** {search_engine.search_engine.dataset['model_info']['model_name']}
                """)
        
        # Main tabs
        with gr.Tabs():
            # Text-to-Image Search Tab
            with gr.TabItem("📝 Text-to-Image Search"):
                gr.Markdown("### Enter a text description to find similar images:")
                
                with gr.Row():
                    with gr.Column(scale=2):
                        text_input = gr.Textbox(
                            label="Search Query",
                            placeholder="e.g., 'dog playing in the park', 'beautiful sunset over water'",
                            lines=2
                        )
                        
                        with gr.Row():
                            search_btn = gr.Button("🔍 Search Images", variant="primary")
                            clear_btn = gr.Button("Clear", variant="secondary")
                        
                        # Example queries
                        gr.Markdown("**Quick Examples:**")
                        example_queries = [
                            "dog playing fetch",
                            "beautiful sunset over water", 
                            "children playing outdoors",
                            "mountain hiking trail",
                            "colorful flowers in garden"
                        ]
                        
                        with gr.Row():
                            for query in example_queries:
                                gr.Button(query, size="sm").click(
                                    fn=lambda q=query: q,
                                    outputs=text_input
                                )
                
                with gr.Row():
                    with gr.Column():
                        text_results = gr.Textbox(
                            label="Search Results",
                            lines=15,
                            max_lines=20,
                            show_copy_button=True
                        )
                    
                    with gr.Column():
                        text_plot = gr.Plot(label="Similarity Scores")
                
                # Event handlers
                search_btn.click(
                    fn=search_engine.search_images_by_text,
                    inputs=text_input,
                    outputs=[text_results, text_plot]
                )
                
                clear_btn.click(
                    fn=lambda: ("", None),
                    outputs=[text_results, text_plot]
                )
            
            # Image-to-Text Search Tab
            with gr.TabItem("🖼️ Image-to-Text Search"):
                gr.Markdown("### Upload an image to find similar text descriptions:")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        image_input = gr.Image(
                            label="Upload Image",
                            type="pil",
                            height=300
                        )
                        
                        with gr.Row():
                            analyze_btn = gr.Button("🔍 Find Similar Descriptions", variant="primary")
                            clear_img_btn = gr.Button("Clear", variant="secondary")
                    
                    with gr.Column(scale=2):
                        image_results = gr.Textbox(
                            label="Similar Text Descriptions",
                            lines=15,
                            max_lines=20,
                            show_copy_button=True
                        )
                
                with gr.Row():
                    image_plot = gr.Plot(label="Similarity Scores")
                
                # Event handlers
                analyze_btn.click(
                    fn=search_engine.search_texts_by_image,
                    inputs=image_input,
                    outputs=[image_results, image_plot]
                )
                
                clear_img_btn.click(
                    fn=lambda: (None, "", None),
                    outputs=[image_input, image_results, image_plot]
                )
        
        # Footer
        gr.Markdown("""
        ---
        **Built with ❤️ using Gradio and OpenAI CLIP** | For educational purposes | 
        [Learn more about CLIP](https://openai.com/research/clip)
        """)
    
    return demo

def main():
    """Main function to launch the Gradio app."""
    demo = create_gradio_app()
    
    if demo is None:
        print("Failed to create Gradio app. Please check your setup.")
        return
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,  # Set to True if you want to create a public link
        debug=True
    )

if __name__ == "__main__":
    main()
