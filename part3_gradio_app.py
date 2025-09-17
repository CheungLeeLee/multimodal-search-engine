import gradio as gr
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

class MultimodalSearchEngine:
    def __init__(self):
        self.model = None
        self.processor = None
        self.dataset = None
        self.device = None
        self.load_model_and_data()
    
    def load_model_and_data(self):
        """Load CLIP model and preprocessed dataset"""
        try:
            # Load the saved dataset
            with open('flickr8k_embeddings.pkl', 'rb') as f:
                self.dataset = pickle.load(f)
            
            # Set device
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Load CLIP model
            model_name = self.dataset['model_info']['model_name']
            self.model = CLIPModel.from_pretrained(model_name)
            self.processor = CLIPProcessor.from_pretrained(model_name)
            self.model = self.model.to(self.device)
            self.model.eval()
            
            print(f"Model loaded successfully on {self.device}")
            
        except FileNotFoundError:
            raise FileNotFoundError("Dataset file 'flickr8k_embeddings.pkl' not found! Please run Parts 1 and 2 first.")
        except Exception as e:
            raise Exception(f"Error loading model or data: {e}")
    
    def embed_text_query(self, query_text):
        """Embed a text query using CLIP"""
        with torch.no_grad():
            inputs = self.processor(text=[query_text], return_tensors="pt", 
                                 padding=True, truncation=True, max_length=77)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            text_features = self.model.get_text_features(**inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            return text_features.cpu().numpy()[0]
    
    def embed_image_query(self, image):
        """Embed an image query using CLIP"""
        with torch.no_grad():
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            image_features = self.model.get_image_features(**inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            return image_features.cpu().numpy()[0]
    
    def compute_cosine_similarity(self, query_embedding, embeddings_matrix):
        """Compute cosine similarity between query and embeddings"""
        similarities = np.dot(embeddings_matrix, query_embedding)
        return similarities
    
    def search_images_by_text(self, query_text, top_k=5):
        """Search for images using text query"""
        if not query_text or not query_text.strip():
            return "Please enter a search query!", None
        
        try:
            # Embed the query
            query_embedding = self.embed_text_query(query_text)
            
            # Calculate similarities with all unique images
            similarities = self.compute_cosine_similarity(query_embedding, self.dataset['unique_image_embeddings'])
            
            # Get top-k results
            top_indices = np.argsort(similarities)[::-1][:top_k]
            top_similarities = similarities[top_indices]
            
            # Format results
            results_text = f"🔍 Search Results for: '{query_text}'\n\n"
            
            for idx, (img_idx, similarity) in enumerate(zip(top_indices, top_similarities)):
                img_name = self.dataset['unique_images'][img_idx]
                
                # Find captions for this image
                img_captions = [self.dataset['texts'][i] for i, name in enumerate(self.dataset['image_names']) 
                               if name == img_name]
                
                results_text += f"#{idx+1}. {img_name} (Similarity: {similarity:.4f})\n"
                results_text += "Associated Captions:\n"
                for i, caption in enumerate(img_captions[:3]):  # Show max 3 captions
                    results_text += f"  • {caption}\n"
                results_text += "\n"
            
            # Create a summary visualization
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
            ax.bar(range(len(top_similarities)), top_similarities, color='skyblue', alpha=0.7)
            ax.set_xlabel('Rank')
            ax.set_ylabel('Similarity Score')
            ax.set_title(f'Top {len(top_similarities)} Search Results for: "{query_text}"')
            ax.set_xticks(range(len(top_similarities)))
            ax.set_xticklabels([f'#{i+1}' for i in range(len(top_similarities))])
            
            # Add value labels on bars
            for i, v in enumerate(top_similarities):
                ax.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            
            return results_text, fig
            
        except Exception as e:
            return f"Error during search: {e}", None
    
    def search_texts_by_image(self, image, top_k=5):
        """Search for text descriptions using image query"""
        if image is None:
            return "Please upload an image!", None
        
        try:
            # Convert to PIL Image if needed
            if not isinstance(image, Image.Image):
                image = Image.fromarray(image).convert('RGB')
            
            # Embed the image
            query_embedding = self.embed_image_query(image)
            
            # Calculate similarities with all text embeddings
            similarities = self.compute_cosine_similarity(query_embedding, self.dataset['text_embeddings'])
            
            # Get top-k results
            top_indices = np.argsort(similarities)[::-1][:top_k]
            top_similarities = similarities[top_indices]
            
            # Format results
            results_text = f"🔍 Most Similar Text Descriptions:\n\n"
            
            for idx, (text_idx, similarity) in enumerate(zip(top_indices, top_similarities)):
                text = self.dataset['texts'][text_idx]
                img_name = self.dataset['image_names'][text_idx]
                
                results_text += f"#{idx+1}. (Similarity: {similarity:.4f})\n"
                results_text += f"Description: {text}\n"
                results_text += f"From image: {img_name}\n\n"
            
            # Create a summary visualization
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
            ax.barh(range(len(top_similarities)), top_similarities, color='lightcoral', alpha=0.7)
            ax.set_ylabel('Rank')
            ax.set_xlabel('Similarity Score')
            ax.set_title(f'Top {len(top_similarities)} Text Matches for Uploaded Image')
            ax.set_yticks(range(len(top_similarities)))
            ax.set_yticklabels([f'#{i+1}' for i in range(len(top_similarities))])
            
            # Add value labels on bars
            for i, v in enumerate(top_similarities):
                ax.text(v + 0.01, i, f'{v:.3f}', ha='left', va='center')
            
            plt.gca().invert_yaxis()  # Invert y-axis to show #1 at top
            plt.tight_layout()
            
            return results_text, fig
            
        except Exception as e:
            return f"Error during image analysis: {e}", None

# Initialize the search engine
search_engine = MultimodalSearchEngine()

# Define the Gradio interface
def create_gradio_app():
    """Create and configure the Gradio application"""
    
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
                - **Total Images:** {len(search_engine.dataset['unique_images'])}
                - **Total Captions:** {len(search_engine.dataset['texts'])}
                - **Embedding Dimension:** {search_engine.dataset['model_info']['embedding_dim']}
                - **Device:** {search_engine.device}
                - **Model:** {search_engine.dataset['model_info']['model_name']}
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

# Create and launch the app
if __name__ == "__main__":
    demo = create_gradio_app()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,  # Set to True if you want to create a public link
        debug=True
    )