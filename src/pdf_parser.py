"""
Intelligent PDF extraction module with table structure preservation.
"""

import os
import pandas as pd
from typing import List, Dict, Any, Optional
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title
import logging

logger = logging.getLogger(__name__)

class PDFParser:
    """
    Class for extracting text and tables from PDFs while preserving structure.
    """
    
    def __init__(self, ocr_mode: bool = False):
        """
        Args:
            ocr_mode: If True, uses OCR for scanned documents.
        """
        self.ocr_mode = ocr_mode
        self.strategy = "hi_res" if ocr_mode else "auto"
        
    def parse_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Extract various elements from a PDF.
        
        Returns:
            List of elements including text, tables, images.
        """
        try:
            # Extract elements while preserving structure
            elements = partition_pdf(
                filename=pdf_path,
                strategy=self.strategy,           # hi_res for tables and images
                infer_table_structure=True,       # Extract table structure
                extract_image_block_types=["Table", "Image"],  # Extract table images
                extract_image_block_to_payload=True,  # Save as base64
                chunking_strategy="by_title",      # Chunk by title
                languages=["fas", "eng"],          # Persian and English
            )
            
            logger.info(f"✅ Extracted {len(elements)} elements from {pdf_path}")
            return elements
            
        except Exception as e:
            logger.error(f"❌ Error extracting from {pdf_path}: {e}")
            return []
    
    def extract_tables(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Extract tables and convert to usable formats.
        """
        elements = self.parse_pdf(pdf_path)
        tables = []
        
        for i, element in enumerate(elements):
            if element.category == "Table":
                try:
                    # Extract table as HTML
                    table_html = element.metadata.get("text_as_html", "")
                    
                    # Convert HTML to DataFrame
                    if table_html:
                        df = pd.read_html(table_html)[0]
                        
                        # Convert to structured text
                        table_text = df.to_markdown(index=False)
                        
                        tables.append({
                            "id": f"table_{i}",
                            "type": "table",
                            "content": table_text,
                            "html": table_html,
                            "metadata": {
                                "page": element.metadata.page_number,
                                "coordinates": element.metadata.coordinates,
                            }
                        })
                        
                        logger.info(f"📊 Table {i} extracted: {df.shape}")
                        
                except Exception as e:
                    logger.warning(f"⚠️ Error processing table {i}: {e}")
                    continue
        
        return tables
    
    def extract_text_with_tables(self, pdf_path: str) -> List[str]:
        """
        Extract text along with tables in Markdown format.
        Suitable for feeding into embedding models.
        """
        elements = self.parse_pdf(pdf_path)
        chunks = []
        
        current_chunk = []
        
        for element in elements:
            if element.category == "Title":
                # Save previous chunk and start a new one
                if current_chunk:
                    chunks.append("\n".join(current_chunk))
                    current_chunk = []
                current_chunk.append(f"## {element.text}")
                
            elif element.category == "Text":
                current_chunk.append(element.text)
                
            elif element.category == "Table":
                # Extract table to Markdown
                table_html = element.metadata.get("text_as_html", "")
                if table_html:
                    try:
                        df = pd.read_html(table_html)[0]
                        table_md = df.to_markdown(index=False)
                        current_chunk.append("\n### Table\n")
                        current_chunk.append(table_md)
                    except:
                        pass
        
        # Last chunk
        if current_chunk:
            chunks.append("\n".join(current_chunk))
        
        return chunks
    
    def save_tables_to_csv(self, pdf_path: str, output_dir: str):
        """Save tables as CSV files."""
        os.makedirs(output_dir, exist_ok=True)
        tables = self.extract_tables(pdf_path)
        
        for i, table in enumerate(tables):
            # Convert HTML to DataFrame and save
            try:
                df = pd.read_html(table["html"])[0]
                csv_path = os.path.join(output_dir, f"table_{i}.csv")
                df.to_csv(csv_path, index=False)
                logger.info(f"💾 Table {i} saved to {csv_path}")
            except Exception as e:
                logger.error(f"❌ Error saving table {i}: {e}")


# ====== Usage example ======
if __name__ == "__main__":
    # Ensure logs directory exists
    os.makedirs("logs", exist_ok=True)
    
    # Configure logging to write to both console and logs/pdf_parser.log
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('logs/pdf_parser.log', encoding='utf-8')
        ]
    )
    
    parser = PDFParser(ocr_mode=False)
    
    # Test on a sample PDF file
    pdf_file = "sample.pdf"  # Replace with your file
    
    # Extract text with tables
    chunks = parser.extract_text_with_tables(pdf_file)
    print(f"\n📄 Number of chunks: {len(chunks)}")
    
    # Show a sample
    if chunks:
        print("\nSample first chunk:")
        print(chunks[0][:500])
    
    # Extract tables
    tables = parser.extract_tables(pdf_file)
    print(f"\n📊 Number of tables: {len(tables)}")
    
    if tables:
        print("\nSample first table:")
        print(tables[0]["content"])