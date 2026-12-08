from pydantic import BaseModel
from typing import Literal, Optional


class PersonCreate(BaseModel):
    name: str
    known_as: Optional[str] = None
    birth_date: Optional[str] = None
    birth_date_precision: Optional[str] = None
    # The Add family member dialog (app, 2026-11-30) asks these up front.
    sex: Optional[Literal["female", "male"]] = None
    is_living: bool = True
    death_date: Optional[str] = None


class RelationshipAdd(BaseModel):
    rel_type: str  # spouse | child | parent | sibling
    target_id: str
    parent_ids: list[str] = []
    # Spouse only: a marriage that ended, and why. Stored on both MARRIED_TO
    # edges the same way the existing ones are (ended / ended_reason).
    ended: Optional[bool] = None
    ended_reason: Optional[Literal["divorce", "death"]] = None


class Person(BaseModel):
    id: str
    name: str
    known_as: Optional[str] = None
    maiden_name: Optional[str] = None
    former_names: Optional[list[str]] = None
    sex: Optional[str] = None
    birth_date: Optional[str] = None
    birth_date_precision: Optional[str] = None
    birth_place: Optional[str] = None
    death_date: Optional[str] = None
    death_date_precision: Optional[str] = None
    death_place: Optional[str] = None
    burial_place: Optional[str] = None
    immigration_date: Optional[str] = None
    immigration_place: Optional[str] = None
    naturalization_date: Optional[str] = None
    naturalization_place: Optional[str] = None
    ssn: Optional[str] = None
    gedcom_id: Optional[str] = None
    is_living: bool = True
    notes: Optional[str] = None
    avatar: Optional[str] = None
    cover_image: Optional[str] = None
    cover_position: Optional[str] = None  # 'fit' (default) | 'top' | 'center' | 'bottom'
    # Their handwriting, cut from a record: transparent PNGs, one drawn in
    # white for dark backgrounds (the page hero) and one in black for light.
    signature_light: Optional[str] = None
    signature_dark: Optional[str] = None
    # How many media items this person appears in. Already counted to order the
    # list; returning it saves the client asking 523 separate questions.
    photo_count: Optional[int] = None
    email: Optional[str] = None
    biography: Optional[str] = None  # freeform markdown; inline ![caption](path) images float alongside the text
    bio_private: bool = False  # when true, the biography is hidden from non-admin family viewers
