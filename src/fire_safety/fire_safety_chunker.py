import sys
import os
from typing import List, Dict, Any
import logging
from core.chunker import IndustrialChunker

logger = logging.getLogger(__name__)


class FireSafetyChunker:
    """
    Specialized chunker for fire safety documents.
    """

    def __init__(self, config_path: str = None):
        """
        Args:
            config_path: Path to YAML configuration file.
        """
        # Add src path to sys.path for absolute imports
        current_dir = os.path.dirname(__file__)
        project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))

        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        # Load classifier
        try:
            from src.fire_safety.fire_classifier import FireSafetyDocumentClassifier
        except ImportError:
            # Fallback: direct import
            from fire_classifier import FireSafetyDocumentClassifier

        self.classifier = FireSafetyDocumentClassifier(config_path)

        # Create instance of IndustrialChunker
        try:
            from src.core.chunker import IndustrialChunker
        except ImportError:
            # Fallback: direct import
            from core.chunker import IndustrialChunker

        self.base_chunker = IndustrialChunker()

        # Fire-specific chunking strategies
        self.chunking_strategies = {
            'operational': {
                'strategy': 'sequential',
                'chunk_size_tokens': 250,
                'chunk_overlap_tokens': 80,
                'max_table_rows_per_chunk': 5
            },
            'reference': {
                'strategy': 'semantic',
                'chunk_size_tokens': 350,
                'chunk_overlap_tokens': 50,
                'max_table_rows_per_chunk': 10
            },
            'administrative': {
                'strategy': 'hybrid',
                'chunk_size_tokens': 450,
                'chunk_overlap_tokens': 30,
                'max_table_rows_per_chunk': 15
            }
        }

        logger.info(" FireSafetyChunker initialized.")

    def chunk_document(self, text: str, document_id: str = None) -> List[Dict]:
        """
        Chunk a fire safety document using an appropriate strategy.

        Args:
            text: Document text.
            document_id: Optional document ID.

        Returns:
            List of chunks with enhanced metadata.
        """
        logger.info(f" Starting chunking of fire safety document.")

        # Classify document
        doc_type = self.classifier.classify_document(text)
        logger.info(f"   Document type: {doc_type}")

        # Detect priority level
        priority = self.classifier.detect_priority_level(text)
        logger.info(f"   Priority level: {priority}")

        # Extract sections
        sections = self.classifier.extract_sections(text)
        logger.info(f"   Number of sections: {len(sections)}")

        # Get appropriate strategy
        strategy_config = self.chunking_strategies.get(
            doc_type,
            self.chunking_strategies['operational']
        )

        # Update base chunker config
        self.base_chunker.config.update(strategy_config)

        # Perform chunking
        if document_id:
            chunked_doc = self.base_chunker.chunk_document(
                document_id=f"fire_{document_id}",
                text=text
            )
        else:
            chunked_doc = self.base_chunker.chunk_document(
                document_id="fire_unknown_doc",
                text=text
            )

        # Enhance chunks with fire safety metadata
        enhanced_chunks = []

        for i, chunk in enumerate(chunked_doc.chunks):
            # Create enhanced metadata
            enhanced_metadata = {
                'original_metadata': chunk.metadata,
                'fire_safety': {
                    'document_type': doc_type,
                    'priority_level': priority,
                    'is_critical': priority == 'critical',
                    'contains_warning': self._contains_warning(chunk.text),
                    'contains_emergency_numbers': self._contains_emergency_numbers(chunk.text),
                    'contains_chemical_hazards': self._contains_chemical_hazards(chunk.text),
                    'section_count': len(sections),
                    'chunk_sequence': i + 1
                }
            }

            # If chunk contains a warning, escalate priority
            if enhanced_metadata['fire_safety']['contains_warning']:
                enhanced_metadata['fire_safety']['priority_level'] = 'critical'
                enhanced_metadata['fire_safety']['is_critical'] = True

            # Build enhanced chunk
            enhanced_chunk = {
                'text': chunk.text,
                'metadata': enhanced_metadata,
                'chunk_id': f"{chunk.metadata.chunk_id}_fire",
                'token_count': chunk.metadata.token_count,
                'chunk_type': chunk.metadata.chunk_type
            }

            enhanced_chunks.append(enhanced_chunk)

        logger.info(f" Chunking complete: {len(enhanced_chunks)} chunks.")
        return enhanced_chunks

    def _contains_warning(self, text: str) -> bool:
        """Check if the text contains warning indicators."""
        warning_indicators = ['', '', '', 'احتیاط', 'هشدار', 'خطر', 'مراقب']
        return any(indicator in text for indicator in warning_indicators)

    def _contains_emergency_numbers(self, text: str) -> bool:
        """Check if the text contains emergency numbers."""
        emergency_patterns = [
            r'\d{3}',
            r'تلفن\s*اضطراری',
            r'شماره\s*اورانس',
            r'',  # Fire department
            r'',  # Ambulance
            r''   # Police
        ]

        import re
        for pattern in emergency_patterns:
            if re.search(pattern, text):
                return True

        return False

    def _contains_chemical_hazards(self, text: str) -> bool:
        """Check if the text contains chemical hazard keywords."""
        hazard_keywords = [
            'سمی', 'اشتعال', 'انفجار', 'خورنده', 'رادیواکتیو',
            'HAZMAT', 'کلاس A', 'کلاس B', 'کلاس C', 'کلاس D'
        ]

        return any(keyword in text for keyword in hazard_keywords)