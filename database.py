import os
import uuid
from datetime import datetime
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, String, Integer, DateTime, ForeignKey, Text, JSON, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from typing import Generator, Dict, Any
from pymongo import MongoClient
from bson.objectid import ObjectId
from sqlalchemy.types import DateTime
from sqlalchemy import func

# Load environment variables
load_dotenv()

# ============================================
# POSTGRESQL CONFIGURATION
# ============================================
SQLALCHEMY_DATABASE_URL = os.getenv("DATABASE_URL")

if not SQLALCHEMY_DATABASE_URL:
    raise EnvironmentError("DATABASE_URL not found in environment variables. Please check your .env file.")

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=3600  # Recycle connections every hour
)

Base = declarative_base()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# ============================================
# POSTGRESQL MODELS (SQLAlchemy Schemas)
# ============================================

class Walkthrough(Base):
    """Main walkthrough session table"""
    __tablename__ = "walkthroughs"
    id = Column(String, primary_key=True, index=True, default=lambda: str(uuid.uuid4()))
    created_at = Column(DateTime(timezone=True), default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), default=func.now(), onupdate=func.now())
    status = Column(String, default="active", nullable=False)  # active, processing, completed, failed
    report_markdown = Column(Text, nullable=True)
    report_html = Column(Text, nullable=True)  # Store HTML version too
    structured_data = Column(JSON, nullable=True)  # Stores the AI classification JSON
    media_items = relationship("MediaItem", back_populates="walkthrough", cascade="all, delete-orphan")
    transcripts = relationship("Transcript", back_populates="walkthrough", cascade="all, delete-orphan")

class MediaItem(Base):
    """Stores photos/videos uploaded for a walkthrough"""
    __tablename__ = "media_items"
    id = Column(Integer, primary_key=True, index=True)
    walkthrough_id = Column(String, ForeignKey("walkthroughs.id", ondelete="CASCADE"), nullable=False)
    file_type = Column(String, nullable=False)  # "photo", "video"
    file_path = Column(String, nullable=False)  # Relative path from uploads dir
    original_filename = Column(String, nullable=True)
    file_size = Column(Integer, nullable=True)  # Size in bytes
    ai_category = Column(String, nullable=True)  # Safety, Structural, etc.
    ai_description = Column(String, nullable=True)
    ai_confidence = Column(String, nullable=True)  # high, medium, low
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    walkthrough = relationship("Walkthrough", back_populates="media_items")

class Transcript(Base):
    """Stores transcribed audio or manual notes"""
    __tablename__ = "transcripts"
    id = Column(Integer, primary_key=True, index=True)
    walkthrough_id = Column(String, ForeignKey("walkthroughs.id", ondelete="CASCADE"), nullable=False)
    source_type = Column(String, nullable=False)  # "audio", "manual", "video"
    text = Column(Text, nullable=False)
    audio_file_path = Column(String, nullable=True)  # If from audio file
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    walkthrough = relationship("Walkthrough", back_populates="transcripts")

# ============================================
# POSTGRESQL HELPER FUNCTIONS
# ============================================

def get_db() -> Generator:
    """Dependency to get the DB session in FastAPI endpoints."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def init_db():
    """Creates all tables defined in Base's metadata."""
    Base.metadata.create_all(bind=engine)

def drop_all_tables():
    """WARNING: Drops all tables. Use only in development."""
    Base.metadata.drop_all(bind=engine)

# ============================================
# MONGODB CONFIGURATION & CONNECTION
# ============================================

MONGODB_URL = os.getenv("MONGODB_URL")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "vision-AI")
MONGODB_COLLECTION = os.getenv("MONGODB_COLLECTION", "vision-AI")
try:
    mongo_client = MongoClient(MONGODB_URL)
    mongo_db = mongo_client[MONGODB_DATABASE]
    mongo_collection = mongo_db[MONGODB_COLLECTION]
    print(f"✅ MongoDB connected: {MONGODB_DATABASE}.{MONGODB_COLLECTION}")
except Exception as e:
    print(f"❌ MongoDB connection failed: {e}")
    mongo_collection = None

# ============================================
# MONGODB HELPER FUNCTIONS
# ============================================

def store_property_analysis(
    image_data: Dict[str, Any],
    timeline_item: Dict[str, Any],
    damage_analysis: list,
    image_base64: str
) -> str:
    """
    Store property analysis result with image in MongoDB.
    Args:
        image_data: Processed image metadata
        timeline_item: Timeline view data
        damage_analysis: Damage analysis list
        image_base64: Base64 encoded image string
    
    Returns:
        MongoDB document ID
    """
    if mongo_collection is None:
        raise Exception("MongoDB not connected")
    document = {
        "timestamp": datetime.utcnow(),
        "image_metadata": {
            "filename": image_data.get('name'),
            "original_timestamp": image_data.get('timestamp'),
            "size_bytes": image_data.get('size'),
            "dimensions": image_data.get('dimensions')
        },
        "timeline_view": timeline_item,
        "damage_analysis": damage_analysis,
        "image_base64": image_base64,  # Store base64 image
        "status": "completed"
    }
    result = mongo_collection.insert_one(document)
    return str(result.inserted_id)

def get_property_analysis(document_id: str) -> Dict[str, Any]:
    """
    Retrieve property analysis by MongoDB document ID.
    """
    if mongo_collection is None:
        raise Exception("MongoDB not connected")
    document = mongo_collection.find_one({"_id": ObjectId(document_id)})
    if document:
        document['_id'] = str(document['_id'])  # Convert ObjectId to string
        return document
    return None


def get_recent_analyses(limit: int = 10) -> list:
    """
    Get recent property analyses.
    """
    if mongo_collection is None:
        raise Exception("MongoDB not connected")
    cursor = mongo_collection.find().sort("timestamp", -1).limit(limit)
    results = []
    for doc in cursor:
        doc['_id'] = str(doc['_id'])
        results.append(doc)
    return results