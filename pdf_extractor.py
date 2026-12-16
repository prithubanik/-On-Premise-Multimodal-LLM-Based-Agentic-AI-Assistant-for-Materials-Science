import os
import logging
import fitz  # PyMuPDF
from dataclasses import dataclass, field
from typing import List, Iterator

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class ExtractedPage:
    document_id: str
    page_number: int
    page_image_path: str
    # Put fields with default values at the bottom
    raw_text: str = "" 
    local_images: List[str] = field(default_factory=list)

class PDFExtractor:
    def __init__(self, base_image_dir: str = "/app/extracted_images"):
        self.base_image_dir = base_image_dir
        os.makedirs(self.base_image_dir, exist_ok=True)

    def get_fitz_rect(self, page: fitz.Page, box_2d: List[float]) -> fitz.Rect:
        """Converts normalized [0-1000] to physical PDF points."""
        # Handle potential rotation
        rect = page.rect
        ymin, xmin, ymax, xmax = box_2d
        
        return fitz.Rect(
            (xmin / 1000) * rect.width,
            (ymin / 1000) * rect.height,
            (xmax / 1000) * rect.width,
            (ymax / 1000) * rect.height
        )

    def extract_agentic_crop(self, doc: fitz.Document, page_num: int, box_2d: List[float], output_path: str):
        """Uses an existing document handle to perform precision crops."""
        try:
            page = doc[page_num - 1]
            rect = self.get_fitz_rect(page, box_2d)
            # High DPI (300) for technical diagrams
            pix = page.get_pixmap(matrix=fitz.Matrix(300/72, 300/72), clip=rect)
            pix.save(output_path)
            return output_path
        except Exception as e:
            logger.error(f"Crop failed: {e}")
            return None

    def process_document(self, pdf_path: str, document_id: str) -> Iterator[ExtractedPage]:
        """
        Processes a PDF document page by page, yielding results to manage memory efficiently.
        """
        doc_dir = os.path.join(self.base_image_dir, document_id.replace(".pdf", ""))
        os.makedirs(doc_dir, exist_ok=True)

        try:
            with fitz.open(pdf_path) as doc:
                for i, page in enumerate(doc):
                    p_num = i + 1
                    
                    # 1. THE FAST LANE FUEL: Text Extraction
                    text = page.get_text("text").strip()
                    
                    # 2. Optimized Full Page Render (JPEG for storage efficiency)
                    # 150 DPI is enough for the LLM to understand layout
                    pix = page.get_pixmap(matrix=fitz.Matrix(150/72, 150/72))
                    page_img_path = os.path.join(doc_dir, f"page_{p_num}_full.jpg")
                    pix.save(page_img_path)

                    # 3. Raster Image Extraction
                    saved_imgs = []
                    for img_idx, img in enumerate(page.get_images(full=True)):
                        try:
                            xref = img[0]
                            base_img = doc.extract_image(xref)
                            
                            # Filter out tiny artifacts/icons
                            if len(base_img["image"]) > 15000:
                                # Safely get extension, default to png if missing
                                ext = base_img.get('ext', 'png') 
                                img_path = os.path.join(doc_dir, f"p{p_num}_raster_{img_idx}.{ext}")
                                
                                with open(img_path, "wb") as f:
                                    f.write(base_img["image"])
                                saved_imgs.append(img_path)
                                
                        except Exception as img_err:
                            logger.warning(f"Failed to extract raster image {img_idx} on page {p_num}: {img_err}")
                            continue # Skip the broken image and continue processing the rest of the page

                    # Yield the page object immediately (Generator Pattern)
                    yield ExtractedPage(
                        document_id=document_id,
                        page_number=p_num,
                        raw_text=text,
                        page_image_path=page_img_path,
                        local_images=saved_imgs
                    )
                    
        except Exception as e:
            logger.error(f"Critical failure on {document_id}: {e}")
            raise