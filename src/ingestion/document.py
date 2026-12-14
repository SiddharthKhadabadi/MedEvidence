
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Document:

    document_id: str
    title: str
    text: str
    source: str
    source_url: str
    file_path: str
    file_format: str
    sha256: str

    year: Optional[int] = None
    doi: Optional[str] = None
    license: Optional[str] = None
    document_type: str = "unknown"

    drugs: list[str] = field(default_factory=list)
    sections: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

    @property
    def word_count(self):
        return len(self.text.split())
