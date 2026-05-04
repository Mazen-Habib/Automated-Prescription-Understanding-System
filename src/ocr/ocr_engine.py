"""
OCR Engine for extracting text from prescription images.
Uses EasyOCR for multi-language text recognition.
"""

import cv2
import easyocr
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional


class OCREngine:
    """
    OCR Engine for extracting text from prescription images.
    Supports multiple languages and includes image preprocessing.
    """
    
    def __init__(self, languages: List[str] = None, gpu: bool = False):
        """
        Initialize the OCR engine.
        
        Args:
            languages: List of language codes (e.g., ['en', 'ar']). Defaults to English.
            gpu: Whether to use GPU acceleration. Defaults to False.
        """
        self.languages = languages or ['en']
        self.gpu = gpu
        self.reader = easyocr.Reader(self.languages, gpu=self.gpu)
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for better OCR results.
        
        Args:
            image: Input image as numpy array.
            
        Returns:
            Preprocessed image.
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Apply denoising
        denoised = cv2.fastNlMeansDenoising(enhanced, h=10)
        
        # Apply thresholding
        _, thresh = cv2.threshold(denoised, 150, 255, cv2.THRESH_BINARY)
        
        return thresh
    
    def extract_text_from_image(self, image_path: str, preprocess: bool = True) -> Dict:
        """
        Extract text from a prescription image.
        
        Args:
            image_path: Path to the image file.
            preprocess: Whether to preprocess the image. Defaults to True.
            
        Returns:
            Dictionary containing:
                - 'full_text': Complete extracted text
                - 'results': List of detection results with confidence scores
                - 'image': Original image
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Preprocess if requested
        if preprocess:
            processed_image = self.preprocess_image(image)
        else:
            processed_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Run OCR
        results = self.reader.readtext(processed_image)
        
        # Extract text
        full_text = self._format_results(results)
        
        return {
            'full_text': full_text,
            'results': results,
            'image': image,
            'image_path': image_path
        }
    
    def extract_text_from_array(self, image: np.ndarray, preprocess: bool = True) -> Dict:
        """
        Extract text from an image array.
        
        Args:
            image: Image as numpy array.
            preprocess: Whether to preprocess the image. Defaults to True.
            
        Returns:
            Dictionary containing extracted text and results.
        """
        # Preprocess if requested
        if preprocess:
            processed_image = self.preprocess_image(image)
        else:
            processed_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Run OCR
        results = self.reader.readtext(processed_image)
        
        # Extract text
        full_text = self._format_results(results)
        
        return {
            'full_text': full_text,
            'results': results,
            'image': image
        }
    
    def _format_results(self, results: List[List]) -> str:
        """
        Format OCR results into readable text.
        
        Args:
            results: Raw results from EasyOCR.
            
        Returns:
            Formatted text string.
        """
        text_lines = []
        for detection in results:
            text = detection[1]
            confidence = detection[2]
            if confidence > 0.3:  # Filter low confidence results
                text_lines.append(text)
        
        return '\n'.join(text_lines)
    
    def extract_with_confidence(self, image_path: str, min_confidence: float = 0.5) -> Dict:
        """
        Extract text with confidence filtering.
        
        Args:
            image_path: Path to the image file.
            min_confidence: Minimum confidence threshold (0-1).
            
        Returns:
            Filtered results with confidence scores.
        """
        result = self.extract_text_from_image(image_path, preprocess=True)
        
        # Filter results by confidence
        filtered_results = [
            (bbox, text, conf) for bbox, text, conf in result['results']
            if conf >= min_confidence
        ]
        
        result['results'] = filtered_results
        result['full_text'] = self._format_results(filtered_results)
        
        return result


if __name__ == "__main__":
    # Example usage
    engine = OCREngine(languages=['en'])
    print("OCR Engine initialized successfully")
