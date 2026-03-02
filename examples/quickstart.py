#!/usr/bin/env python
"""
Quick start example: De-identify DICOM files

Supported Input Formats:
  - Directory with DICOM files
  - ZIP archives (.zip)
  - TAR archives (.tar)
  - TAR.GZ archives (.tar.gz, .tgz)
  - TAR.BZ2 archives (.tar.bz2, .tbz, .tbz2)
"""
import tempfile
import os
from pathlib import Path
from deid_lab.pipeline.batch import BatchPipeline

def main():
    """Example usage of DEID Lab pipeline."""
    
    print("DEID Lab - Quick Start Example")
    print("=" * 50)
    
    # Get recipe path
    recipe_path = Path(__file__).parent.parent / "recipes" / "example_recipe.dicom"
    
    if not recipe_path.exists():
        print(f"Error: Recipe file not found at {recipe_path}")
        print("Please ensure example_recipe.dicom exists in recipes/ directory")
        return
    
    print(f"Recipe: {recipe_path}")
    
    # Create temporary directories for demo
    with tempfile.TemporaryDirectory() as tmpdir:
        input_dir = os.path.join(tmpdir, "input")
        output_dir = os.path.join(tmpdir, "output")
        audit_dir = os.path.join(tmpdir, "audit")
        
        os.makedirs(input_dir)
        
        print(f"\nInput directory: {input_dir}")
        print(f"Output directory: {output_dir}")
        print(f"Audit directory: {audit_dir}")
        
        print("\nNote: This is a demo with empty input directory.")
        print("To process real files:")
        print(f"  1. Place DICOM files in {input_dir}")
        print(f"  2. (Or use ZIP/TAR archives - see examples below)")
        print(f"  3. Run the pipeline as shown below:")
        
        # Initialize pipeline
        try:
            pipeline = BatchPipeline(
                recipe_path=str(recipe_path),
                enable_ocr=False,  # Disable for demo
                use_gpu=False
            )
            
            print("\n✓ Pipeline initialized successfully")
            
            # Run job (will process 0 files in demo)
            job = pipeline.run_job(
                input_dir=input_dir,
                output_dir=output_dir,
                audit_dir=audit_dir
            )
            
            print(f"\n✓ Job completed: {job.job_id}")
            print(f"  Status: {job.status}")
            print(f"  Processed: {job.processed_files}/{job.total_files}")
            
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 50)
    print("USAGE EXAMPLES:")
    print("\n1. Process directory:")
    print("   pipeline = BatchPipeline(recipe_path='recipe.dicom')")
    print("   job = pipeline.run_job(input_dir='./input', output_dir='./output')")
    
    print("\n2. Process ZIP archive (preserve format):")
    print("   pipeline = BatchPipeline(recipe_path='recipe.dicom')")
    print("   job = pipeline.run_job(input_dir='data.zip', output_dir='output.zip')")
    
    print("\n3. Process TAR.GZ archive (output uncompressed):")
    print("   pipeline = BatchPipeline('recipe.dicom', preserve_archive_format=False)")
    print("   job = pipeline.run_job(input_dir='data.tar.gz', output_dir='./output')")
    
    print("\n4. Process with lookup table & path ID replacement:")
    print("   pipeline = BatchPipeline(")
    print("       recipe_path='recipe.dicom',")
    print("       lookup_table='lookup_table.tsv',")
    print("       replace_path_ids=True")
    print("   )")
    print("   job = pipeline.run_job(input_dir='data.zip', output_dir='output.zip')")
    
    print("\nFor full usage, run:")
    print("  python -m deid_lab --help")
    print("  python examples/archive_processing.py --help")

if __name__ == "__main__":
    main()

