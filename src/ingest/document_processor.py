"""
Document Ingestion Pipeline for GraphRAG
Supports: Documents (PDF, DOCX), Images, Audio, Plain Text
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union
from dataclasses import dataclass

# Document processing
import PyPDF2
import docx
from PIL import Image

# Audio processing (placeholder - librosa would be installed for full audio support)
# import librosa
import base64
import mimetypes

@dataclass
class ProcessedDocument:
    """Container for processed document content"""
    content: str
    metadata: Dict
    doc_type: str
    file_path: Optional[str] = None
    
class DocumentProcessor:
    """Processes various document types for GraphRAG ingestion"""
    
    def __init__(self, temp_dir: str = "./temp"):
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
    def process_file(self, file_path: Union[str, Path]) -> ProcessedDocument:
        """Process a single file and extract text content"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
            
        mime_type, _ = mimetypes.guess_type(str(file_path))
        
        # Determine file type and process accordingly
        if file_path.suffix.lower() == '.pdf':
            return self._process_pdf(file_path)
        elif file_path.suffix.lower() in ['.docx', '.doc']:
            return self._process_docx(file_path)
        elif file_path.suffix.lower() in ['.txt', '.md']:
            return self._process_text(file_path)
        elif file_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.gif']:
            return self._process_image(file_path)
        elif file_path.suffix.lower() in ['.wav', '.mp3', '.m4a']:
            return self._process_audio(file_path)
        else:
            # Try to process as text
            return self._process_text(file_path)
    
    def _process_pdf(self, file_path: Path) -> ProcessedDocument:
        """Extract text from PDF files"""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                
                for page_num, page in enumerate(pdf_reader.pages):
                    text += f"\\n--- Page {page_num + 1} ---\\n"
                    text += page.extract_text()
                    
                metadata = {
                    'num_pages': len(pdf_reader.pages),
                    'file_size': file_path.stat().st_size,
                    'created_at': file_path.stat().st_ctime
                }
                
                return ProcessedDocument(
                    content=text.strip(),
                    metadata=metadata,
                    doc_type='pdf',
                    file_path=str(file_path)
                )
                
        except Exception as e:
            self.logger.error(f"Error processing PDF {file_path}: {e}")
            raise
    
    def _process_docx(self, file_path: Path) -> ProcessedDocument:
        """Extract text from DOCX files"""
        try:
            doc = docx.Document(file_path)
            text = ""
            
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\\n"
                
            # Extract table content
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        text += cell.text + " "
                    text += "\\n"
                    
            metadata = {
                'paragraphs': len(doc.paragraphs),
                'tables': len(doc.tables),
                'file_size': file_path.stat().st_size,
                'created_at': file_path.stat().st_ctime
            }
            
            return ProcessedDocument(
                content=text.strip(),
                metadata=metadata,
                doc_type='docx',
                file_path=str(file_path)
            )
            
        except Exception as e:
            self.logger.error(f"Error processing DOCX {file_path}: {e}")
            raise
    
    def _process_text(self, file_path: Path) -> ProcessedDocument:
        """Process plain text files"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
                
            metadata = {
                'file_size': file_path.stat().st_size,
                'created_at': file_path.stat().st_ctime,
                'lines': len(content.split('\\n'))
            }
            
            return ProcessedDocument(
                content=content,
                metadata=metadata,
                doc_type='text',
                file_path=str(file_path)
            )
            
        except Exception as e:
            self.logger.error(f"Error processing text file {file_path}: {e}")
            raise
    
    def _process_image(self, file_path: Path) -> ProcessedDocument:
        """Process image files - for now, extract metadata and prepare for OCR/Vision models"""
        try:
            with Image.open(file_path) as img:
                # Basic image metadata
                metadata = {
                    'width': img.width,
                    'height': img.height,
                    'format': img.format,
                    'mode': img.mode,
                    'file_size': file_path.stat().st_size,
                    'created_at': file_path.stat().st_ctime
                }
                
                # For now, we'll store the image path for later processing with vision models
                # In production, you'd want to use OCR (Tesseract) or vision models here
                content = f"IMAGE: {file_path.name}\\nDimensions: {img.width}x{img.height}\\nFormat: {img.format}"
                
                return ProcessedDocument(
                    content=content,
                    metadata=metadata,
                    doc_type='image',
                    file_path=str(file_path)
                )
                
        except Exception as e:
            self.logger.error(f"Error processing image {file_path}: {e}")
            raise
    
    def _process_audio(self, file_path: Path) -> ProcessedDocument:
        """Process audio files - placeholder for speech-to-text"""
        try:
            # For now, just extract basic metadata
            # In production, you'd use speech-to-text services like Whisper
            metadata = {
                'file_size': file_path.stat().st_size,
                'created_at': file_path.stat().st_ctime,
                'format': file_path.suffix.lower()
            }
            
            # Placeholder content - in practice, this would be transcribed text
            content = f"AUDIO: {file_path.name}\\n[Audio transcription would be processed here using speech-to-text]"
            
            return ProcessedDocument(
                content=content,
                metadata=metadata,
                doc_type='audio',
                file_path=str(file_path)
            )
            
        except Exception as e:
            self.logger.error(f"Error processing audio {file_path}: {e}")
            raise
    
    def process_batch(self, file_paths: List[Union[str, Path]]) -> List[ProcessedDocument]:
        """Process multiple files in batch"""
        results = []
        
        for file_path in file_paths:
            try:
                doc = self.process_file(file_path)
                results.append(doc)
                self.logger.info(f"Successfully processed: {file_path}")
            except Exception as e:
                self.logger.error(f"Failed to process {file_path}: {e}")
                continue
                
        return results