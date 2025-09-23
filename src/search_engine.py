"""
Part 2: Search Engine Implementation
Multimodal Search Engine - Text-Image Search with OpenAI CLIP

This module implements the core search functionality for the multimodal search engine.
"""

import os
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import torch
from transformers import CLIPProcessor, CLIPModel
from tqdm import tqdm
import warnings
import time
warnings.filterwarnings('ignore')

class MultimodalSearchEngine:
    """Core search engine for multimodal text-image search."""
    
    def __init__(self, dataset_file='flickr8k_embeddings.pkl'):
        """
        Initialize the search engine.
        
        Args:
            dataset_file (str): Path to the preprocessed dataset file
        """
        self.dataset_file = dataset_file
        self.model = None
        self.processor = None
        self.dataset = None
        self.device = None
        self.load_model_and_data()
    
    def load_model_and_data(self):
        """Load CLIP model and preprocessed dataset."""
        try:
            # Load the saved dataset
            with open(self.dataset_file, 'rb') as f:
                self.dataset = pickle.load(f)
            
            print("Dataset loaded successfully from Part 1!")
            print(f"Number of text-image pairs: {len(self.dataset['texts'])}")
            print(f"Number of unique images: {len(self.dataset['unique_images'])}")
            print(f"Embedding dimension: {self.dataset['model_info']['embedding_dim']}")
            
            # Set device
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"Using device: {self.device}")
            
            # Load CLIP model
            model_name = self.dataset['model_info']['model_name']
            self.model = CLIPModel.from_pretrained(model_name)
            self.processor = CLIPProcessor.from_pretrained(model_name)
            self.model = self.model.to(self.device)
            self.model.eval()
            
            print(f"Model loaded: {model_name}")
            
        except FileNotFoundError:
            print("Error: flickr8k_embeddings.pkl not found!")
            print("Please run Part 1 first to generate the embeddings.")
            raise
        except Exception as e:
            print(f"Error loading model or data: {e}")
            raise
    
    def embed_text_query(self, query_text):
        """
        Embed a text query using the CLIP model.
        
        Args:
            query_text (str): The search query
            
        Returns:
            numpy.ndarray: Normalized embedding vector
        """
        with torch.no_grad():
            inputs = self.processor(text=[query_text], return_tensors="pt", 
                                 padding=True, truncation=True, max_length=77)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            text_features = self.model.get_text_features(**inputs)
            # Normalize embedding
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            return text_features.cpu().numpy()[0]
    
    def embed_image_query(self, image):
        """
        Embed an image query using the CLIP model.
        
        Args:
            image (PIL.Image): Input image
            
        Returns:
            numpy.ndarray: Normalized embedding vector
        """
        with torch.no_grad():
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            image_features = self.model.get_image_features(**inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            return image_features.cpu().numpy()[0]
    
    def compute_cosine_similarity(self, query_embedding, embeddings_matrix):
        """
        Compute cosine similarity between query and all embeddings.
        
        Args:
            query_embedding (numpy.ndarray): Query embedding vector
            embeddings_matrix (numpy.ndarray): Matrix of embeddings to compare against
            
        Returns:
            numpy.ndarray: Similarity scores
        """
        # Since embeddings are already normalized, dot product = cosine similarity
        similarities = np.dot(embeddings_matrix, query_embedding)
        return similarities
    
    def search_images_by_text(self, query_text, top_k=5):
        """
        Search for images using a text query.
        
        Args:
            query_text (str): The search query
            top_k (int): Number of top results to return
            
        Returns:
            dict: Search results with similarities, image names, and captions
        """
        print(f"Searching for: '{query_text}'")
        
        # Embed the query
        query_embedding = self.embed_text_query(query_text)
        
        # Calculate similarities with all unique images
        similarities = self.compute_cosine_similarity(query_embedding, self.dataset['unique_image_embeddings'])
        
        # Get top-k results
        top_indices = np.argsort(similarities)[::-1][:top_k]
        top_similarities = similarities[top_indices]
        
        # Collect results
        results = {
            'query': query_text,
            'top_indices': top_indices,
            'top_similarities': top_similarities,
            'top_images': [self.dataset['unique_images'][idx] for idx in top_indices],
            'top_captions': []
        }
        
        # Find captions for each top image
        for img_name in results['top_images']:
            img_captions = [self.dataset['texts'][i] for i, name in enumerate(self.dataset['image_names']) 
                           if name == img_name]
            results['top_captions'].append(img_captions)
        
        return results
    
    def search_texts_by_image(self, image, top_k=5):
        """
        Search for text descriptions using image query.
        
        Args:
            image (PIL.Image): Input image
            top_k (int): Number of top results to return
            
        Returns:
            dict: Search results with similarities, text descriptions, and image names
        """
        # Embed the image
        query_embedding = self.embed_image_query(image)
        
        # Calculate similarities with all text embeddings
        similarities = self.compute_cosine_similarity(query_embedding, self.dataset['text_embeddings'])
        
        # Get top-k results
        top_indices = np.argsort(similarities)[::-1][:top_k]
        top_similarities = similarities[top_indices]
        
        # Collect results
        results = {
            'query_type': 'image',
            'top_indices': top_indices,
            'top_similarities': top_similarities,
            'top_texts': [self.dataset['texts'][idx] for idx in top_indices],
            'top_images': [self.dataset['image_names'][idx] for idx in top_indices]
        }
        
        return results
    
    def search_with_filters(self, query_text, min_similarity=0.1, max_results=10):
        """
        Advanced search with similarity filtering.
        
        Args:
            query_text (str): Search query
            min_similarity (float): Minimum similarity threshold
            max_results (int): Maximum number of results
            
        Returns:
            dict: Filtered search results
        """
        print(f"Advanced search for: '{query_text}'")
        print(f"Min similarity: {min_similarity}, Max results: {max_results}")
        
        # Embed query
        query_embedding = self.embed_text_query(query_text)
        
        # Calculate similarities
        similarities = self.compute_cosine_similarity(query_embedding, self.dataset['unique_image_embeddings'])
        
        # Filter by minimum similarity
        valid_indices = np.where(similarities >= min_similarity)[0]
        valid_similarities = similarities[valid_indices]
        
        # Sort and limit results
        sorted_indices = np.argsort(valid_similarities)[::-1][:max_results]
        final_indices = valid_indices[sorted_indices]
        final_similarities = valid_similarities[sorted_indices]
        
        # Collect results
        results = {
            'query': query_text,
            'total_matches': len(valid_indices),
            'returned_results': len(final_similarities),
            'top_indices': final_indices,
            'top_similarities': final_similarities,
            'top_images': [self.dataset['unique_images'][idx] for idx in final_indices],
            'top_captions': []
        }
        
        # Find captions for each result
        for img_name in results['top_images']:
            img_captions = [self.dataset['texts'][i] for i, name in enumerate(self.dataset['image_names']) 
                           if name == img_name]
            results['top_captions'].append(img_captions)
        
        print(f"Found {results['total_matches']} matches above threshold")
        print(f"Returning top {results['returned_results']} results")
        
        return results
    
    def analyze_search_results(self, results):
        """
        Provide detailed analysis of search results.
        
        Args:
            results (dict): Search results from search_images_by_text
        """
        query = results['query']
        top_similarities = results['top_similarities']
        top_images = results['top_images']
        top_captions = results['top_captions']
        
        print(f"\n{'='*60}")
        print(f"DETAILED ANALYSIS FOR QUERY: '{query}'")
        print(f"{'='*60}")
        
        # Overall statistics
        print(f"\nSimilarity Score Analysis:")
        print(f"- Highest similarity: {top_similarities[0]:.4f}")
        print(f"- Lowest similarity: {top_similarities[-1]:.4f}")
        print(f"- Average similarity: {np.mean(top_similarities):.4f}")
        print(f"- Similarity range: {top_similarities[0] - top_similarities[-1]:.4f}")
        
        # Analyze why these results were returned
        print(f"\nWhy These Images Were Retrieved:")
        
        # Extract keywords from query
        query_words = set(query.lower().split())
        
        print(f"\nQuery keywords: {query_words}")
        
        for idx, (img_name, similarity, captions) in enumerate(zip(top_images, top_similarities, top_captions)):
            print(f"\n#{idx+1}. {img_name} (similarity: {similarity:.4f})")
            
            if captions:
                # Find matching words between query and captions
                all_caption_words = set()
                matching_captions = []
                
                for caption in captions:
                    caption_words = set(caption.lower().split())
                    all_caption_words.update(caption_words)
                    
                    # Check for word overlap
                    overlap = query_words.intersection(caption_words)
                    if overlap:
                        matching_captions.append((caption, overlap))
                
                # Overall word overlap
                total_overlap = query_words.intersection(all_caption_words)
                
                print(f"   Word overlap with query: {total_overlap}")
                
                if matching_captions:
                    print("   Relevant captions:")
                    for caption, overlap in matching_captions:
                        print(f"   - '{caption}' (matches: {overlap})")
                else:
                    print("   - No direct word overlap, but semantic similarity detected")
            else:
                print("   - No captions available for analysis")
        
        # Semantic analysis
        print(f"\nSemantic Analysis:")
        print("The CLIP model finds semantic relationships beyond exact word matches.")
        print("High similarity scores indicate the model detected relevant visual concepts")
        print("even when there might not be exact keyword matches.")
        
        if top_similarities[0] > 0.3:
            print("✓ Strong semantic match found (>0.3 similarity)")
        elif top_similarities[0] > 0.2:
            print("✓ Moderate semantic match found (>0.2 similarity)")  
        else:
            print("⚠ Weak semantic match - consider refining query")
    
    def calculate_performance_metrics(self):
        """Calculate and display search engine performance metrics."""
        print(f"\n{'='*60}")
        print("SEARCH ENGINE PERFORMANCE SUMMARY")
        print(f"{'='*60}")
        
        # Dataset statistics
        print(f"Dataset Statistics:")
        print(f"- Total images in database: {len(self.dataset['unique_images'])}")
        print(f"- Total text-image pairs: {len(self.dataset['texts'])}")
        print(f"- Average captions per image: {len(self.dataset['texts'])/len(self.dataset['unique_images']):.2f}")
        print(f"- Embedding dimension: {len(self.dataset['unique_image_embeddings'][0])}")
        
        # Model information
        print(f"\nModel Information:")
        print(f"- Model used: {self.dataset['model_info']['model_name']}")
        print(f"- Device: {self.device}")
        print(f"- Embedding space: Shared text-image space")
        
        # Performance characteristics
        print(f"\nSearch Performance:")
        print(f"- Search method: Cosine similarity in embedding space")
        print(f"- Time complexity: O(n) where n = number of images")
        print(f"- Space complexity: O(n × d) where d = embedding dimension")
        
        # Test query performance
        test_queries = [
            "dog playing fetch",
            "beautiful landscape",
            "person walking",
            "colorful flowers"
        ]
        
        total_time = 0
        for query in test_queries:
            start_time = time.time()
            _ = self.search_images_by_text(query, top_k=5)
            end_time = time.time()
            query_time = end_time - start_time
            total_time += query_time
        
        avg_time = total_time / len(test_queries)
        print(f"\nTiming Results (average over {len(test_queries)} queries):")
        print(f"- Average query time: {avg_time:.3f} seconds")
        print(f"- Queries per second: {1/avg_time:.1f}")
    
    def display_search_results(self, results, show_captions=True):
        """
        Display search results with images and information.
        
        Args:
            results (dict): Search results from search_images_by_text
            show_captions (bool): Whether to show captions
        """
        query = results['query']
        top_images = results['top_images']
        top_similarities = results['top_similarities']
        top_captions = results['top_captions']
        
        print(f"\n{'='*60}")
        print(f"SEARCH RESULTS FOR: '{query}'")
        print(f"{'='*60}")
        
        # Check if we have any results
        if len(top_images) == 0:
            print("No results found matching the criteria.")
            print("Try lowering the minimum similarity threshold or using different keywords.")
            return
        
        # Display results in text format
        print("Displaying results in text format:")
        for idx, (img_name, similarity, captions) in enumerate(zip(top_images, top_similarities, top_captions)):
            print(f"\n#{idx+1}. Image: {img_name}")
            print(f"   Similarity Score: {similarity:.4f}")
            
            if show_captions and captions:
                print("   Associated Captions:")
                for i, caption in enumerate(captions[:3]):  # Show max 3 captions
                    print(f"   - {caption}")
                if len(captions) > 3:
                    print(f"   ... and {len(captions)-3} more captions")

def main():
    """Main function to demonstrate the search engine."""
    # Initialize search engine
    search_engine = MultimodalSearchEngine()
    
    # Test the search functionality with different queries
    test_queries = [
        "dog playing in the park",
        "beautiful sunset over water",
        "children playing outdoors"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print("TESTING SEARCH FUNCTIONALITY")
        print(f"{'='*60}")
        
        results = search_engine.search_images_by_text(query, top_k=5)
        search_engine.display_search_results(results)
        search_engine.analyze_search_results(results)
    
    # Calculate performance metrics
    search_engine.calculate_performance_metrics()
    
    print(f"\n{'='*60}")
    print("PART 2 COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")
    print("✓ Implemented text-to-image search functionality")
    print("✓ Created cosine similarity-based retrieval system") 
    print("✓ Built visualization tools for results")
    print("✓ Added detailed analysis capabilities")
    print("✓ Included advanced search features")
    print("✓ Provided performance metrics")
    print("\nThe search engine is ready for use!")
    print("You can now search for images using natural language queries.")

if __name__ == "__main__":
    main()
