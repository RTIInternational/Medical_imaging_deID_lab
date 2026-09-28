"""Batch processing over a directory, an archive or an S3 prefix."""
from deid_lab.pipeline.batch import BatchPipeline

# 9c removed ``ParallelS3Pipeline`` and ``ArchiveResult`` from this
# namespace. Both were exported and neither had a caller; see the note
# at the foot of ``batch.py`` before adding a parallel path back.
__all__ = ["BatchPipeline"]
