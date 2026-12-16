import os
import time
import logging
import shutil
from temporal_loop import TemporalProcessor
from pdf_extractor import PDFExtractor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [WORKER] - %(message)s')
logger = logging.getLogger(__name__)

# Directories to monitor
WATCH_DIRS = [
    "/app/documents/professor_docs",
    "/app/documents/shared_docs"
]

def ensure_processed_dirs():
    """Creates a '_processed' folder inside each watch directory."""
    for d in WATCH_DIRS:
        proc_dir = os.path.join(d, "_processed")
        os.makedirs(proc_dir, exist_ok=True)

def run_watcher_loop():
    logger.info("Starting Background Ingestion Worker...")
    ensure_processed_dirs()
    
    temporal_processor = TemporalProcessor()
    pdf_extractor = PDFExtractor()
    
    while True:
        for watch_dir in WATCH_DIRS:
            if not os.path.exists(watch_dir):
                continue
                
            for filename in os.listdir(watch_dir):
                if not filename.lower().endswith('.pdf'):
                    continue
                    
                file_path = os.path.join(watch_dir, filename)
                doc_id = filename.replace(".pdf", "")
                
                # Check if it already exists in Qdrant
                if temporal_processor.check_document_exists(doc_id):
                    logger.info(f"Skipping {filename} - already in database.")
                    # Move it to processed folder
                    shutil.move(file_path, os.path.join(watch_dir, "_processed", filename))
                    continue
                
                logger.info(f"🔥 Found new document: {filename}. Starting processing...")
                try:
                    # 1. Extract Pages & Images (FIXED: Wrapped in list())
                    extracted_pages = list(pdf_extractor.process_document(pdf_path=file_path, document_id=doc_id))
                    total_pages = len(extracted_pages)
                    
                    # 2. Agentic Temporal Loop
                    for idx, page_data in enumerate(extracted_pages):
                        is_last = (idx == total_pages - 1)
                        temporal_processor.process_page_and_store(page_data, is_last)
                    
                    # 3. Move to processed folder upon success
                    shutil.move(file_path, os.path.join(watch_dir, "_processed", filename))
                    logger.info(f"✅ Successfully completed and archived: {filename}")
                    
                except Exception as e:
                    logger.error(f"Failed to process {filename}: {e}")
                    time.sleep(10) # Pause on error before retrying
        
        # Sleep for 30 seconds before scanning the folders again
        time.sleep(30)

if __name__ == "__main__":
    run_watcher_loop()