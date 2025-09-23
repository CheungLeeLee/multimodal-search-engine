"""
Part 1: Data Preprocessing and Embedding Generation
Multimodal Search Engine - Text-Image Search with OpenAI CLIP

This module handles the preprocessing of the Flickr8k dataset and generates
CLIP embeddings for both images and text captions.
"""

import os
import pandas as pd
import numpy as np
import pickle
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
from transformers import CLIPProcessor, CLIPModel
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """Handles data preprocessing and embedding generation for the multimodal search engine."""
    
    def __init__(self, dataset_path="Flickr8k", model_name="openai/clip-vit-base-patch32"):
        """
        Initialize the data preprocessor.
        
        Args:
            dataset_path (str): Path to the Flickr8k dataset
            model_name (str): CLIP model name to use
        """
        self.dataset_path = dataset_path
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.processor = None
        
        print(f"Using device: {self.device}")
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
    
    def load_model(self):
        """Load the CLIP model and processor."""
        print("Loading CLIP model...")
        try:
            self.model = CLIPModel.from_pretrained(self.model_name)
            self.processor = CLIPProcessor.from_pretrained(self.model_name)
            self.model = self.model.to(self.device)
            self.model.eval()
            print(f"✓ Model loaded successfully: {self.model_name}")
            print(f"✓ Model on device: {self.device}")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            raise
    
    def load_flickr8k_dataset(self):
        """
        Load and parse the Flickr8k dataset with proper caption handling.
        
        Returns:
            pd.DataFrame: Dataset with image names and captions
        """
        images_path = os.path.join(self.dataset_path, "Images")
        
        try:
            # Get actual image files
            actual_images = [f for f in os.listdir(images_path) if f.endswith('.jpg')]
            print(f"Found {len(actual_images)} actual Flickr8k images")
            
            # Check for caption files
            captions_dir = os.path.join(self.dataset_path, "captions.txt")
            captions_file = os.path.join(captions_dir, "captions.txt")
            
            print(f"Looking for captions file at: {os.path.abspath(captions_file)}")
            
            if os.path.exists(captions_file) and os.path.isfile(captions_file):
                print(f"✓ Found captions file: {captions_file}")
                return self._load_captions_manually(captions_file, actual_images)
            else:
                print(f"✗ Captions file not found at: {captions_file}")
                return self._create_fallback_dataset(actual_images)
                
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return self._create_fallback_dataset(actual_images)
    
    def _load_captions_manually(self, caption_file, actual_images):
        """Manually parse captions file with proper Flickr8k format handling."""
        try:
            data = []
            print(f"Reading caption file: {caption_file}")
            
            # Read the entire file
            with open(caption_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # Parse Flickr8k caption format: image.jpg,caption text
            for line in lines:
                line = line.strip()
                if not line or line.startswith('image,caption'):
                    continue
                    
                if ',' in line and ('.jpg' in line or '.jpeg' in line):
                    parts = line.split(',', 1)
                    if len(parts) == 2:
                        image_name = parts[0].strip()
                        caption = parts[1].strip()
                        data.append({'image_name': image_name, 'caption': caption})
            
            if data:
                df = pd.DataFrame(data)
                grouped = df.groupby('image_name')['caption'].apply(list).reset_index()
                grouped.columns = ['image_name', 'captions']
                
                # Filter to only include images we actually have
                grouped = grouped[grouped['image_name'].isin(actual_images)]
                
                print(f"Successfully parsed {len(grouped)} images with {len(data)} captions")
                return grouped
            else:
                print("No valid caption data found in file")
                return None
                
        except Exception as e:
            print(f"Error parsing caption file: {e}")
            return None
    
    def _create_fallback_dataset(self, actual_images, sample_size=1000):
        """Create fallback dataset with actual images."""
        print("Creating fallback dataset with actual images...")
        
        # Use subset for faster processing
        selected_images = actual_images[:sample_size]
        
        data = []
        for img_name in selected_images:
            # Create better fallback captions by analyzing filename
            filename_no_ext = os.path.splitext(img_name)[0]
            parts = filename_no_ext.split('_')
            
            # Try to extract descriptive information from filename
            if len(parts) > 1 and not parts[0].isdigit():
                descriptive_part = parts[0]
                captions = [
                    f"A photo showing {descriptive_part.replace('-', ' ')}",
                    f"Image of {descriptive_part.replace('-', ' ')}",
                    f"{descriptive_part.replace('-', ' ')} in a photograph"
                ]
            else:
                # Generic fallback captions
                captions = [
                    f"A photograph from the Flickr8k dataset",
                    f"Image content captured in {img_name}",
                    f"Visual scene from the Flickr8k collection"
                ]
            
            data.append({
                'image_name': img_name,
                'captions': captions
            })
        
        df = pd.DataFrame(data)
        print(f"Created fallback dataset with {len(df)} images")
        return df
    
    def verify_dataset_images(self, df, images_path):
        """Verify that dataset images actually exist on disk."""
        print("Verifying dataset integrity...")
        
        existing_images = []
        missing_count = 0
        
        for idx, row in df.iterrows():
            image_name = row['image_name']
            image_path = os.path.join(images_path, image_name)
            
            if os.path.exists(image_path):
                existing_images.append(row)
            else:
                missing_count += 1
        
        print(f"✓ {len(existing_images)} images exist on disk")
        print(f"✗ {missing_count} images missing")
        
        if existing_images:
            df_verified = pd.DataFrame(existing_images).reset_index(drop=True)
            return df_verified
        else:
            return None
    
    def generate_text_embeddings(self, texts, batch_size=32):
        """Generate embeddings for text using CLIP model."""
        embeddings = []
        
        print(f"Generating text embeddings for {len(texts)} texts...")
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Text embeddings"):
            batch_texts = texts[i:i+batch_size]
            
            inputs = self.processor(text=batch_texts, return_tensors="pt", 
                                 padding=True, truncation=True, max_length=77)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                text_features = self.model.get_text_features(**inputs)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                embeddings.append(text_features.cpu().numpy())
        
        return np.vstack(embeddings)
    
    def generate_image_embeddings(self, image_names, images_path, batch_size=16):
        """Generate embeddings for REAL Flickr8k images."""
        embeddings = []
        successful_images = []
        failed_images = []
        
        print(f"Generating image embeddings for {len(image_names)} images...")
        print(f"Images path: {os.path.abspath(images_path)}")
        
        for i in tqdm(range(0, len(image_names), batch_size), desc="Image embeddings"):
            batch_names = image_names[i:i+batch_size]
            batch_images = []
            batch_successful = []
            
            for img_name in batch_names:
                img_path = os.path.join(images_path, img_name)
                try:
                    image = Image.open(img_path).convert('RGB')
                    batch_images.append(image)
                    batch_successful.append(img_name)
                except Exception as e:
                    failed_images.append(f"{img_name}: {e}")
            
            if batch_images:  # Only process if we have valid images
                try:
                    inputs = self.processor(images=batch_images, return_tensors="pt")
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    
                    with torch.no_grad():
                        image_features = self.model.get_image_features(**inputs)
                        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                        embeddings.append(image_features.cpu().numpy())
                        successful_images.extend(batch_successful)
                        
                except Exception as e:
                    print(f"Error processing batch: {e}")
                    failed_images.extend([f"{name}: batch_error" for name in batch_successful])
        
        if embeddings:
            all_embeddings = np.vstack(embeddings)
            print(f"✓ Successfully processed {len(successful_images)} images")
            print(f"✗ Failed to process {len(failed_images)} images")
            
            if failed_images:
                print("First 5 failed images:")
                for fail in failed_images[:5]:
                    print(f"  - {fail}")
            
            return all_embeddings, successful_images
        else:
            print("✗ No images were successfully processed!")
            return None, []
    
    def create_final_dataset(self, df, text_embeddings, image_embeddings_raw, successful_images):
        """Create the final dataset with all embeddings."""
        # Filter dataset to only include successfully processed images
        df_final = df[df['image_name'].isin(successful_images)].reset_index(drop=True)
        
        # Regenerate text data for filtered dataset
        final_texts = []
        final_image_names = []
        final_text_to_image_mapping = []
        
        for idx, row in df_final.iterrows():
            image_name = row['image_name']
            captions = row['captions'] if isinstance(row['captions'], list) else [row['captions']]
            
            for caption in captions:
                final_texts.append(caption)
                final_image_names.append(image_name)
                final_text_to_image_mapping.append(idx)
        
        # Generate text embeddings for final dataset
        print("Generating final text embeddings...")
        final_text_embeddings = self.generate_text_embeddings(final_texts)
        
        # Create image embeddings dict for quick lookup
        image_embeddings_dict = {img_name: embedding 
                               for img_name, embedding in zip(successful_images, image_embeddings_raw)}
        
        # Create image embeddings array matching text order
        final_image_embeddings = np.array([
            image_embeddings_dict.get(img_name, np.zeros(final_text_embeddings.shape[1])) 
            for img_name in final_image_names
        ])
        
        # Create final dataset
        dataset = {
            'texts': final_texts,
            'image_names': final_image_names,
            'text_embeddings': final_text_embeddings,
            'image_embeddings': final_image_embeddings,
            'text_to_image_mapping': final_text_to_image_mapping,
            'unique_images': successful_images,
            'unique_image_embeddings': image_embeddings_raw,
            'model_info': {
                'model_name': self.model_name,
                'embedding_dim': final_text_embeddings.shape[1],
                'device_used': self.device
            }
        }
        
        print(f"\n✓ Final dataset created successfully!")
        print(f"✓ Text-image pairs: {len(dataset['texts'])}")
        print(f"✓ Unique images: {len(dataset['unique_images'])}")
        print(f"✓ Embedding dimension: {dataset['model_info']['embedding_dim']}")
        
        return dataset
    
    def save_dataset(self, dataset, output_file='flickr8k_embeddings.pkl'):
        """Save the processed dataset to files."""
        print(f"Saving dataset to {output_file}...")
        
        try:
            with open(output_file, 'wb') as f:
                pickle.dump(dataset, f)
            print("✓ Dataset saved successfully!")
            
            # Save additional components
            np.save('text_embeddings.npy', dataset['text_embeddings'])
            np.save('image_embeddings.npy', dataset['unique_image_embeddings'])
            
            # Save metadata
            metadata_df = pd.DataFrame({
                'text': dataset['texts'],
                'image_name': dataset['image_names'],
                'text_to_image_idx': dataset['text_to_image_mapping']
            })
            metadata_df.to_csv('metadata.csv', index=False)
            
            print("✓ Additional files saved:")
            print("  - text_embeddings.npy")
            print("  - image_embeddings.npy")
            print("  - metadata.csv")
            
        except Exception as e:
            print(f"✗ Error saving dataset: {e}")
            raise
    
    def process_full_dataset(self):
        """Process the complete dataset from start to finish."""
        print("Starting full dataset processing...")
        
        # Load model
        self.load_model()
        
        # Load dataset
        df = self.load_flickr8k_dataset()
        if df is None:
            raise ValueError("Failed to load dataset")
        
        # Verify dataset
        images_path = os.path.join(self.dataset_path, "Images")
        df_verified = self.verify_dataset_images(df, images_path)
        if df_verified is None:
            raise ValueError("No verified images found")
        
        df = df_verified
        
        # Generate embeddings
        unique_images = df['image_name'].unique()
        print(f"Processing {len(unique_images)} unique images...")
        
        image_embeddings_raw, successful_images = self.generate_image_embeddings(
            unique_images, images_path
        )
        
        if image_embeddings_raw is None:
            raise ValueError("Image embedding generation failed")
        
        # Create final dataset
        dataset = self.create_final_dataset(df, None, image_embeddings_raw, successful_images)
        
        # Save dataset
        self.save_dataset(dataset)
        
        print("\n✓ PART 1 COMPLETED SUCCESSFULLY!")
        print("You can now proceed to Part 2 (Search Functionality)")
        
        return dataset

def main():
    """Main function to run the data preprocessing."""
    preprocessor = DataPreprocessor()
    dataset = preprocessor.process_full_dataset()
    return dataset

if __name__ == "__main__":
    main()
