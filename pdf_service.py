"""
PDF Report Generation Service for Construction Walkthrough Reports
Uses ReportLab to create professional PDF reports with embedded photos
"""

from io import BytesIO
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any
import re

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, 
    Paragraph, 
    Spacer, 
    Image, 
    PageBreak,
    Table,
    TableStyle,
    KeepTogether
)
from reportlab.pdfgen import canvas
from PIL import Image as PILImage

# ============================================
# PDF STYLING CONFIGURATION
# ============================================

class PDFStyles:
    """Custom styles for the PDF report"""
    
    @staticmethod
    def get_custom_styles():
        """Create and return custom paragraph styles"""
        styles = getSampleStyleSheet()
        
        # Title Style
        styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1a4d8f'),
            spaceAfter=30,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        ))
        
        # Section Header Style
        styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#2c5f8d'),
            spaceAfter=12,
            spaceBefore=20,
            fontName='Helvetica-Bold',
            borderWidth=0,
            borderColor=colors.HexColor('#2c5f8d'),
            borderPadding=5
        ))
        
        # Subsection Header Style
        styles.add(ParagraphStyle(
            name='SubsectionHeader',
            parent=styles['Heading3'],
            fontSize=13,
            textColor=colors.HexColor('#34495e'),
            spaceAfter=8,
            spaceBefore=12,
            fontName='Helvetica-Bold'
        ))
        
        # Body Text Style
        styles.add(ParagraphStyle(
            name='CustomBody',
            parent=styles['BodyText'],
            fontSize=10,
            leading=14,
            textColor=colors.black,
            alignment=TA_JUSTIFY,
            spaceAfter=10
        ))
        
        # Bullet Point Style
        styles.add(ParagraphStyle(
            name='BulletPoint',
            parent=styles['BodyText'],
            fontSize=10,
            leading=14,
            leftIndent=20,
            spaceAfter=6,
            bulletIndent=10
        ))
        
        # Photo Caption Style
        styles.add(ParagraphStyle(
            name='PhotoCaption',
            parent=styles['BodyText'],
            fontSize=9,
            textColor=colors.HexColor('#555555'),
            alignment=TA_CENTER,
            spaceAfter=10,
            fontName='Helvetica-Oblique'
        ))
        
        # Metadata Style
        styles.add(ParagraphStyle(
            name='Metadata',
            parent=styles['BodyText'],
            fontSize=9,
            textColor=colors.HexColor('#666666'),
            spaceAfter=6
        ))
        
        return styles

# ============================================
# HEADER AND FOOTER CANVAS
# ============================================

class HeaderFooterCanvas(canvas.Canvas):
    """Custom canvas to add headers and footers to each page"""
    
    def __init__(self, *args, **kwargs):
        canvas.Canvas.__init__(self, *args, **kwargs)
        self.pages = []
        
    def showPage(self):
        self.pages.append(dict(self.__dict__))
        self._startPage()
        
    def save(self):
        page_count = len(self.pages)
        for page_num, page in enumerate(self.pages, start=1):
            self.__dict__.update(page)
            self.draw_page_decorations(page_num, page_count)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)
        
    def draw_page_decorations(self, page_num, page_count):
        """Draw header and footer on each page"""
        # Header
        self.saveState()
        self.setFont('Helvetica', 8)
        self.setFillColor(colors.HexColor('#888888'))
        
        # Header line
        self.setStrokeColor(colors.HexColor('#2c5f8d'))
        self.setLineWidth(2)
        self.line(0.75 * inch, 10.5 * inch, 7.75 * inch, 10.5 * inch)
        
        # Header text
        self.drawString(0.75 * inch, 10.7 * inch, "Construction Walkthrough Report")
        self.drawRightString(7.75 * inch, 10.7 * inch, 
                            f"Generated: {datetime.now().strftime('%B %d, %Y')}")
        
        # Footer
        self.setFont('Helvetica', 8)
        self.drawCentredString(4.25 * inch, 0.5 * inch, 
                              f"Page {page_num} of {page_count}")
        
        # Footer line
        self.setStrokeColor(colors.HexColor('#cccccc'))
        self.setLineWidth(1)
        self.line(0.75 * inch, 0.7 * inch, 7.75 * inch, 0.7 * inch)
        
        self.restoreState()

# ============================================
# IMAGE PROCESSING
# ============================================

def process_image_for_pdf(image_path: str, max_width: float = 6.5 * inch, 
                         max_height: float = 4.5 * inch) -> Image:
    """
    Process and resize image to fit in PDF while maintaining aspect ratio
    
    Args:
        image_path: Path to the image file
        max_width: Maximum width in points
        max_height: Maximum height in points
    
    Returns:
        ReportLab Image object
    """
    try:
        # Open image with PIL to get dimensions
        pil_img = PILImage.open(image_path)
        img_width, img_height = pil_img.size
        
        # Calculate aspect ratio
        aspect = img_height / float(img_width)
        
        # Determine final dimensions
        if img_width > max_width:
            final_width = max_width
            final_height = final_width * aspect
        else:
            final_width = img_width
            final_height = img_height
            
        # Check if height is too large
        if final_height > max_height:
            final_height = max_height
            final_width = final_height / aspect
            
        # Create ReportLab Image
        img = Image(image_path, width=final_width, height=final_height)
        return img
        
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None

# ============================================
# MARKDOWN PARSING
# ============================================

def parse_markdown_to_pdf_elements(markdown_text: str, styles, 
                                   base_path: Path = None) -> List:
    """
    Parse markdown text and convert to ReportLab elements
    
    Args:
        markdown_text: Markdown formatted text
        styles: ReportLab styles dictionary
        base_path: Base path for photo references
    
    Returns:
        List of ReportLab flowable elements
    """
    elements = []
    lines = markdown_text.split('\n')
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        # Skip empty lines
        if not line:
            i += 1
            continue
            
        # H1 Headers (# Title)
        if line.startswith('# '):
            text = line[2:].strip()
            # Remove emoji if present
            text = re.sub(r'[^\w\s-]', '', text)
            elements.append(Paragraph(text, styles['CustomTitle']))
            elements.append(Spacer(1, 0.2 * inch))
            
        # H2 Headers (## Section)
        elif line.startswith('## '):
            text = line[3:].strip()
            # Remove emoji if present
            text = re.sub(r'[^\w\s-]', '', text)
            elements.append(Spacer(1, 0.15 * inch))
            elements.append(Paragraph(text, styles['SectionHeader']))
            
        # H3 Headers (### Subsection)
        elif line.startswith('### '):
            text = line[4:].strip()
            text = re.sub(r'[^\w\s-]', '', text)
            elements.append(Paragraph(text, styles['SubsectionHeader']))
            
        # Bullet points
        elif line.startswith('- ') or line.startswith('* '):
            text = line[2:].strip()
            bullet_text = f"• {text}"
            elements.append(Paragraph(bullet_text, styles['BulletPoint']))
            
        # Photo reference marker
        elif line.startswith('[PHOTO_REF:'):
            category = line.split(':')[1].rstrip(']').strip()
            if base_path:
                # This will be handled by the main function
                elements.append(Spacer(1, 0.1 * inch))
                elements.append(Paragraph(
                    f"<i>Photos for {category} section appear below</i>", 
                    styles['PhotoCaption']
                ))
            
        # Horizontal rule
        elif line.startswith('---'):
            elements.append(Spacer(1, 0.1 * inch))
            elements.append(Table(
                [['']], 
                colWidths=[7 * inch],
                style=[('LINEABOVE', (0, 0), (-1, 0), 1, colors.HexColor('#cccccc'))]
            ))
            elements.append(Spacer(1, 0.1 * inch))
            
        # Bold text (** or __)
        elif '**' in line or '__' in line:
            # Convert markdown bold to HTML
            text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', line)
            text = re.sub(r'__(.*?)__', r'<b>\1</b>', text)
            elements.append(Paragraph(text, styles['Metadata']))
            
        # Regular paragraph
        else:
            if line:
                elements.append(Paragraph(line, styles['CustomBody']))
                
        i += 1
    
    return elements

# ============================================
# MAIN PDF GENERATION FUNCTION
# ============================================

def generate_pdf_from_walkthrough(walkthrough, media_items: List, 
                                  upload_dir: Path = Path("uploads")) -> BytesIO:
    """
    Generate a complete PDF report from walkthrough data
    
    Args:
        walkthrough: Walkthrough database object
        media_items: List of MediaItem database objects
        upload_dir: Base directory for uploaded files
    
    Returns:
        BytesIO buffer containing the PDF
    """
    # Create buffer
    buffer = BytesIO()
    
    # Create PDF document
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=1.2 * inch,
        bottomMargin=0.9 * inch,
        title=f"Walkthrough Report {walkthrough.id}",
        author="Construction Walkthrough System"
    )
    
    # Get styles
    styles = PDFStyles.get_custom_styles()
    
    # Build story (content)
    story = []
    
    # ============================================
    # COVER PAGE
    # ============================================
    
    # Title
    story.append(Spacer(1, 1 * inch))
    story.append(Paragraph("CONSTRUCTION WALKTHROUGH REPORT", styles['CustomTitle']))
    story.append(Spacer(1, 0.5 * inch))
    
    # Metadata table
    metadata = [
        ['Report Date:', datetime.now().strftime('%B %d, %Y at %I:%M %p')],
        #['Created:', walkthrough.created_at.strftime('%B %d, %Y at %I:%M %p')],
        ['Status:', walkthrough.status.upper()],
        ['Total Photos:', str(len(media_items))],
    ]
    
    metadata_table = Table(metadata, colWidths=[2 * inch, 4.5 * inch])
    metadata_table.setStyle(TableStyle([
        ('FONT', (0, 0), (-1, -1), 'Helvetica', 10),
        ('FONT', (0, 0), (0, -1), 'Helvetica-Bold', 10),
        ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#2c5f8d')),
        ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
        ('ALIGN', (1, 0), (1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cccccc'))
    ]))
    
    story.append(metadata_table)
    story.append(Spacer(1, 0.5 * inch))
    
    # Summary box
    if walkthrough.structured_data and 'categories' in walkthrough.structured_data:
        categories = walkthrough.structured_data['categories']
        summary_text = f"""
        <b>Report Summary:</b><br/>
        This comprehensive walkthrough report covers {len(categories)} distinct categories 
        with detailed photo documentation and voice annotations. Each section provides 
        specific observations and recommendations based on on-site inspection.
        """
        story.append(Paragraph(summary_text, styles['CustomBody']))
    
    story.append(PageBreak())
    
    # ============================================
    # REPORT BODY (FROM MARKDOWN)
    # ============================================
    
    if walkthrough.report_markdown:
        # Parse markdown to PDF elements
        report_elements = parse_markdown_to_pdf_elements(
            walkthrough.report_markdown, 
            styles,
            base_path=upload_dir
        )
        
        # Process report and inject photos at appropriate locations
        structured_data = walkthrough.structured_data or {}
        categorized_photos = structured_data.get('categorized_photos', {})
        
        for element in report_elements:
            story.append(element)
            
            # Check if this is a photo reference marker
            if isinstance(element, Paragraph):
                text = element.getPlainText() if hasattr(element, 'getPlainText') else ''
                if 'Photos for' in text and 'section appear below' in text:
                    # Extract category name
                    category = text.split('Photos for ')[1].split(' section')[0]
                    
                    # Find photos for this category
                    if category in categorized_photos:
                        story.append(Spacer(1, 0.2 * inch))
                        
                        for photo_data in categorized_photos[category]:
                            photo_idx = photo_data.get('photo_index', 0)
                            
                            if photo_idx < len(media_items):
                                media_item = media_items[photo_idx]
                                photo_path = upload_dir / media_item.file_path
                                
                                if photo_path.exists():
                                    # Add photo
                                    img = process_image_for_pdf(str(photo_path))
                                    if img:
                                        photo_elements = [
                                            Spacer(1, 0.1 * inch),
                                            img,
                                        ]
                                        
                                        # Add caption with AI description
                                        caption_text = f"<b>Photo {photo_idx + 1}:</b> "
                                        if media_item.ai_description:
                                            caption_text += media_item.ai_description
                                        else:
                                            caption_text += photo_data.get('description', 'No description')
                                        
                                        photo_elements.append(
                                            Paragraph(caption_text, styles['PhotoCaption'])
                                        )
                                        photo_elements.append(Spacer(1, 0.2 * inch))
                                        
                                        # Keep photo and caption together
                                        story.append(KeepTogether(photo_elements))
    
    # ============================================
    # PHOTO APPENDIX (All Photos)
    # ============================================
    
    if media_items:
        story.append(PageBreak())
        story.append(Paragraph("Photo Appendix", styles['CustomTitle']))
        story.append(Spacer(1, 0.3 * inch))
        story.append(Paragraph(
            "Complete collection of all photos captured during the walkthrough", 
            styles['CustomBody']
        ))
        story.append(Spacer(1, 0.2 * inch))
        
        for idx, media_item in enumerate(media_items, start=1):
            photo_path = upload_dir / media_item.file_path
            
            if photo_path.exists():
                # Add photo
                img = process_image_for_pdf(str(photo_path))
                if img:
                    photo_elements = [
                        Spacer(1, 0.15 * inch),
                        img,
                    ]
                    
                    # Caption with metadata
                    caption_parts = [f"<b>Photo {idx}</b>"]
                    if media_item.ai_category:
                        caption_parts.append(f"Category: {media_item.ai_category}")
                    if media_item.ai_description:
                        caption_parts.append(media_item.ai_description)
                    if media_item.original_filename:
                        caption_parts.append(f"File: {media_item.original_filename}")
                    
                    caption_text = " | ".join(caption_parts)
                    photo_elements.append(Paragraph(caption_text, styles['PhotoCaption']))
                    photo_elements.append(Spacer(1, 0.2 * inch))
                    
                    story.append(KeepTogether(photo_elements))
    
    # ============================================
    # BUILD PDF
    # ============================================
    
    try:
        # Build with custom canvas for headers/footers
        doc.build(story, canvasmaker=HeaderFooterCanvas)
        buffer.seek(0)
        return buffer
        
    except Exception as e:
        print(f"Error building PDF: {e}")
        raise Exception(f"PDF generation failed: {str(e)}")


# ============================================
# UTILITY FUNCTION FOR JSON-BASED PDF
# ============================================

def generate_pdf_from_json(json_data: Dict[str, Any]) -> BytesIO:
    """
    Generate PDF from raw JSON data structure (alternative method)
    Useful for custom report formats
    
    Args:
        json_data: Dictionary containing report data
    
    Returns:
        BytesIO buffer containing the PDF
    """
    buffer = BytesIO()
    
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=1.2 * inch,
        bottomMargin=0.9 * inch
    )
    
    styles = PDFStyles.get_custom_styles()
    story = []
    
    # Add title
    title = json_data.get('title', 'Report')
    story.append(Paragraph(title, styles['CustomTitle']))
    story.append(Spacer(1, 0.3 * inch))
    
    # Add content sections
    for section in json_data.get('sections', []):
        # Section header
        story.append(Paragraph(section.get('header', ''), styles['SectionHeader']))
        
        # Section content
        for content_item in section.get('content', []):
            if isinstance(content_item, str):
                story.append(Paragraph(content_item, styles['CustomBody']))
            elif isinstance(content_item, dict):
                # Handle structured content (tables, images, etc.)
                pass
        
        story.append(Spacer(1, 0.2 * inch))
    
    doc.build(story, canvasmaker=HeaderFooterCanvas)
    buffer.seek(0)
    return buffer