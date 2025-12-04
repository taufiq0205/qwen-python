import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add src to path
sys.path.append(str(Path(__file__).parent))

# Mock dependencies before importing pdf_classifier
sys.modules['torch'] = MagicMock()
sys.modules['transformers'] = MagicMock()
sys.modules['PIL'] = MagicMock()
sys.modules['fitz'] = MagicMock()

from pdf_classifier import PDFClassifier

def test_sampling_logic():
    print("Testing sampling logic with 100 pages...")
    
    # Mock fitz
    with patch('pdf_classifier.fitz') as mock_fitz:
        # Mock document
        mock_doc = MagicMock()
        mock_doc.__len__.return_value = 100
        mock_fitz.open.return_value = mock_doc
        
        # Mock page and pixmap
        mock_page = MagicMock()
        mock_pix = MagicMock()
        mock_pix.width = 100
        mock_pix.height = 100
        mock_pix.samples = b'\x00' * (100 * 100 * 3)
        mock_page.get_pixmap.return_value = mock_pix
        mock_doc.__getitem__.return_value = mock_page
        
        # Initialize classifier (mocking model loading to save time)
        with patch('pdf_classifier.Qwen3VLForConditionalGeneration'), \
             patch('pdf_classifier.AutoProcessor'), \
             patch('pdf_classifier.torch'):
            
            classifier = PDFClassifier(model_id="dummy")
            
            # Run extraction
            # We don't need to actually extract images, just want to see which pages were accessed
            # But the method returns images. We can check the calls to doc.__getitem__
            
            classifier.extract_images_from_pdf(Path("dummy.pdf"))
            
            # Check which pages were accessed
            accessed_pages = [call.args[0] for call in mock_doc.__getitem__.call_args_list]
            accessed_pages.sort()
            
            print(f"Accessed pages: {accessed_pages}")
            print(f"Total pages accessed: {len(accessed_pages)}")
            
            # Expected pages
            # Head: 0, 1, 2, 3, 4
            # Tail: 95, 96, 97, 98, 99
            # Mid: 5 to 95, step 9 -> 5, 14, 23, 32, 41, 50, 59, 68, 77, 86
            expected_pages = [0, 1, 2, 3, 4, 5, 14, 23, 32, 41, 50, 59, 68, 77, 86, 95, 96, 97, 98, 99]
            expected_pages.sort()
            
            if accessed_pages == expected_pages:
                print("SUCCESS: Sampling logic matches expectation.")
            else:
                print(f"FAILURE: Expected {expected_pages}, got {accessed_pages}")
                sys.exit(1)

if __name__ == "__main__":
    test_sampling_logic()
