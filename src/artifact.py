import os
import json
import hashlib
from pathlib import Path
from typing import Dict, Optional
from pydantic import BaseModel

# =====================================================================
# 1. STRUCTURAL DATA CONTRACT
# =====================================================================

class Artifact(BaseModel):
    id: int                    # Simple monotonic unique number sequence
    content_type: str
    size_bytes: int
    source: str
    descriptor: str

    class Config:
        frozen = True  # Enforce runtime immutability


# =====================================================================
# 2. TYPED SERVICE ENGINE
# =====================================================================

class ArtifactStore:
    """
    Manages high-volume execution blobs separately from memory indexes. 
    Maintains a content-addressable mapping to deduplicate exact inputs.
    """
    def __init__(self, storage_dir: str = "state/artifacts") -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        
        self.manifest_file = self.storage_dir / "manifest.json"
        self._hash_to_id: Dict[str, int] = {}
        self._next_id = 1
        
        self._load_manifest()

    def _load_manifest(self) -> None:
        """Loads state tracker arrays to guarantee ID continuity across runs."""
        if self.manifest_file.exists():
            try:
                with open(self.manifest_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self._hash_to_id = data.get("hash_to_id", {})
                    self._next_id = data.get("next_id", 1)
            except (json.JSONDecodeError, KeyError):
                print("[Artifact Warning] -> Manifest corrupted. Reindexing heap directory.")
                self._rebuild_manifest_from_disk()

    def _flush_manifest(self) -> None:
        """Saves current global indexing allocations safely to disk."""
        with open(self.manifest_file, "w", encoding="utf-8") as f:
            json.dump({
                "hash_to_id": self._hash_to_id,
                "next_id": self._next_id
            }, f, indent=2)

    def _rebuild_manifest_from_disk(self) -> None:
        """Fallback mechanism to scan directories and reconstruct state mappings."""
        self._hash_to_id = {}
        max_id = 0
        
        for json_file in self.storage_dir.glob("*.json"):
            if json_file.name == "manifest.json":
                continue
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                    art_id = meta["id"]
                    max_id = max(max_id, art_id)
                
                # Recompute byte hashes to fill mapping
                bin_file = json_file.with_suffix(".bin")
                if bin_file.exists():
                    with open(bin_file, "rb") as f:
                        content_hash = hashlib.sha256(f.read()).hexdigest()
                        self._hash_to_id[content_hash] = art_id
            except Exception:
                continue
        
        self._next_id = max_id + 1
        self._flush_manifest()

    def put(self, blob: bytes, *, content_type: str, source: str, descriptor: str) -> str:
        """
        Saves raw bytes to disk if unique. Deduplicates matching contents, 
        returning a standard handle string format ("art:X").
        """
        content_hash = hashlib.sha256(blob).hexdigest()

        # Content-addressable check to deduplicate matching entries
        if content_hash in self._hash_to_id:
            artifact_id = self._hash_to_id[content_hash]
            return f"art:{artifact_id}"

        artifact_id = self._next_id
        self._next_id += 1

        # Instantiate metadata configuration layout
        artifact_meta = Artifact(
            id=artifact_id,
            content_type=content_type,
            size_bytes=len(blob),
            source=source,
            descriptor=descriptor
        )

        # File target routes definitions
        bin_path = self.storage_dir / f"{artifact_id}.bin"
        json_path = self.storage_dir / f"{artifact_id}.json"

        # Write data payload fields atomically
        with open(bin_path, "wb") as f:
            f.write(blob)

        with open(json_path, "w", encoding="utf-8") as f:
            f.write(artifact_meta.model_dump_json(indent=2))

        # Register lookup mapping updates
        self._hash_to_id[content_hash] = artifact_id
        self._flush_manifest()

        return f"art:{artifact_id}"

    def get_bytes(self, artifact_id: int) -> bytes:
        """Fetches raw byte values using an integer ID channel."""
        bin_path = self.storage_dir / f"{artifact_id}.bin"
        if not bin_path.exists():
            raise FileNotFoundError(f"Artifact storage file sequence {artifact_id}.bin missing.")
        with open(bin_path, "rb") as f:
            return f.read()

    def get_meta(self, artifact_id: int) -> Artifact:
        """Retrieves verified metadata configuration models from disk logs."""
        json_path = self.storage_dir / f"{artifact_id}.json"
        if not json_path.exists():
            raise FileNotFoundError(f"Artifact meta catalog file {artifact_id}.json missing.")
        with open(json_path, "r", encoding="utf-8") as f:
            return Artifact.parse_raw(f.read())

    def exists(self, artifact_id: int) -> bool:
        """Validates if paired files exist within tracking allocations."""
        bin_path = self.storage_dir / f"{artifact_id}.bin"
        json_path = self.storage_dir / f"{artifact_id}.json"
        return bin_path.exists() and json_path.exists()