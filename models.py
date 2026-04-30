from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import ForeignKey
from sqlalchemy import JSON
from sqlalchemy.orm import Mapped, mapped_column, relationship

db = SQLAlchemy()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Restaurant(db.Model):
    __tablename__ = "restaurants"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)

    reviews: Mapped[list["Review"]] = relationship(back_populates="restaurant")
    batches: Mapped[list["BatchUpload"]] = relationship(back_populates="restaurant")


class Review(db.Model):
    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(primary_key=True)
    restaurant_id: Mapped[int] = mapped_column(ForeignKey("restaurants.id"), index=True)
    text: Mapped[str]

    vader_scores: Mapped[dict] = mapped_column(JSON)
    textblob_polarity: Mapped[float]
    textblob_subjectivity: Mapped[float]
    aspect_scores: Mapped[dict] = mapped_column(JSON)

    source: Mapped[str] = mapped_column(default="single")
    created_at: Mapped[datetime] = mapped_column(default=utcnow, index=True)

    restaurant: Mapped["Restaurant"] = relationship(back_populates="reviews")
    batch_id: Mapped[int | None] = mapped_column(
        ForeignKey("batch_uploads.id"), nullable=True, index=True
    )
    batch: Mapped[Optional["BatchUpload"]] = relationship(back_populates="reviews")


class BatchUpload(db.Model):
    __tablename__ = "batch_uploads"

    id: Mapped[int] = mapped_column(primary_key=True)
    restaurant_id: Mapped[int] = mapped_column(ForeignKey("restaurants.id"), index=True)
    filename: Mapped[str]
    row_count: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(default=utcnow, index=True)

    gemini_summary: Mapped[str | None] = mapped_column(nullable=True)

    restaurant: Mapped["Restaurant"] = relationship(back_populates="batches")
    reviews: Mapped[list["Review"]] = relationship(back_populates="batch")

