from __future__ import annotations
from sqlalchemy import Integer, String, Text, JSON, Boolean, Date
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from .db import Base
from sqlalchemy.orm import Mapped, mapped_column

class Candidate(Base):
    """
    Model for a Candidate.
    Stores their profile text for TF-IDF matching.
    """
    __tablename__ = "candidates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # Core identity
    first_name: Mapped[str] = mapped_column(String(255), nullable=True)
    last_name: Mapped[str] = mapped_column(String(255), nullable=True)
    dob: Mapped[Date] = mapped_column(Date, nullable=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    phone: Mapped[str] = mapped_column(String(50), nullable=True)
    alt_phone: Mapped[str] = mapped_column(String(50), nullable=True)
    gender: Mapped[str] = mapped_column(String(50), nullable=True)
    category: Mapped[str] = mapped_column(String(50), nullable=True)

    # Address
    address1: Mapped[str] = mapped_column(Text, nullable=True)
    address2: Mapped[str] = mapped_column(Text, nullable=True)
    pincode: Mapped[str] = mapped_column(String(20), nullable=True)

    # Stores the candidate's structured education data (JSONB)
    education: Mapped[dict] = mapped_column(JSONB, nullable=True)

    # Stores the candidate's skills for matching
    skills: Mapped[list] = mapped_column(ARRAY(Text), nullable=True)
    languages: Mapped[list] = mapped_column(ARRAY(Text), nullable=True)

    # Location fields
    state: Mapped[str] = mapped_column(String(100), nullable=True)
    district: Mapped[str] = mapped_column(String(100), nullable=True)

    # This field holds the candidate's "resume text" for TF-IDF
    profile_text: Mapped[str] = mapped_column(Text, nullable=True)

    # Resume specific fields
    resume_path: Mapped[str] = mapped_column(String(512), nullable=True)
    resume_summary: Mapped[str] = mapped_column(Text, nullable=True)

    @property
    def name(self) -> str:
        fn = self.first_name or ""
        ln = self.last_name or ""
        full = f"{fn} {ln}".strip()
        return full or (self.email or "Candidate")

    @property
    def tfidf_text(self) -> str:
        parts = [
            self.profile_text,
            " ".join(self.skills or []),
            " ".join(self.languages or []),
        ]
        # Flatten education JSONB to text
        try:
            for e in (self.education or {}).get("history", []):
                parts.extend([
                    str(e.get("qualification", "")),
                    str(e.get("course", "")),
                    str(e.get("specialization", "")),
                ])
        except Exception:
            pass
        return " ".join([str(p) for p in parts if p])

class Internship(Base):
    """
    Model for an Internship.
    Stores all data from the structured 'post_internship' form.
    """
    __tablename__ = "internships"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # Section 1: Core Details
    title: Mapped[str] = mapped_column(Text, nullable=False)
    sector: Mapped[str] = mapped_column(Text, nullable=True)
    area_field: Mapped[str] = mapped_column(Text, nullable=True)
    openings: Mapped[int] = mapped_column(Integer, nullable=True)
    description: Mapped[str] = mapped_column(Text, nullable=True)

    # Section 2: Location
    state: Mapped[str] = mapped_column(Text, nullable=True)
    district: Mapped[str] = mapped_column(Text, nullable=True)

    # Section 3: Qualification Details
    min_qualification: Mapped[str] = mapped_column(Text, nullable=True)
    course: Mapped[str] = mapped_column(Text, nullable=True)
    specialization: Mapped[str] = mapped_column(Text, nullable=True)
    score_requirements: Mapped[list] = mapped_column(JSONB, nullable=True)

    # Section 3.1 & 3.2: Skills
    required_skills: Mapped[list] = mapped_column(ARRAY(Text), nullable=True)
    preferred_skills: Mapped[list] = mapped_column(ARRAY(Text), nullable=True)

    # Section 4: Special Requirements (Structured) — DB has only list
    special_requirements_list: Mapped[list] = mapped_column(ARRAY(Text), nullable=True)

    # This field will be generated on-the-fly for the TF-IDF model
    # and does NOT need to be a database column
    @property
    def tfidf_text(self):
        """Combines structured fields into a single string for TF-IDF."""
        parts = [
            self.title,
            self.sector,
            self.area_field,
            self.description,
            self.min_qualification,
            self.course,
            self.specialization
        ]
        parts.extend(self.required_skills or [])
        parts.extend(self.preferred_skills or [])
        parts.extend(self.special_requirements_list or [])

        # Filter out None or empty strings and join
        return " ".join([str(part) for part in parts if part])
