#!/usr/bin/env python
"""
Comprehensive MNIST Machine Unlearning Pipeline
Runs all steps sequentially:
1. SISA Training
2. Differential Privacy Training
3. Selective Unlearning
4. Privacy Metrics Calculation
5. Membership Inference Attack Evaluation
6. Comprehensive Visualization
"""

import subprocess
import sys
import os
import time

def run_script(script_name, description):
    """Run a Python script and monitor output"""
    print("\n" + "="*70)
    print(f"STEP: {description}")
    print(f"Script: {script_name}")
    print("="*70)
    
    try:
        start_time = time.time()
        result = subprocess.run(
            [sys.executable, script_name],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=False,
            text=True
        )
        elapsed = time.time() - start_time
        
        if result.returncode == 0:
            print(f"\n✓ {description} completed successfully ({elapsed:.1f}s)")
            return True
        else:
            print(f"\n✗ {description} failed with return code {result.returncode}")
            return False
    except Exception as e:
        print(f"\n✗ Error running {script_name}: {str(e)}")
        return False

def clear_old_models():
    """Remove stale or corrupted model files before pipeline execution."""
    for filename in ["aggregated_model.pth", "sisa_aggregated_model.pth", "unlearned_model.pth", "amnesiac_unlearned_model.pth"]:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
        if os.path.exists(path):
            try:
                os.remove(path)
                print(f"Removed old file: {filename}")
            except Exception:
                print(f"Warning: could not remove old file: {filename}")


def main():
    print("\n" + "#"*70)
    print("# COMPREHENSIVE MNIST MACHINE UNLEARNING PIPELINE")
    print("#"*70)
    print("\nThis pipeline will execute all steps sequentially:")
    print("  1. SISA Training - Sharded Isolated Trained Aggregated")
    print("  2. Differential Privacy Training - Privacy-preserving learning")
    print("  3. Selective Unlearning - Remove specific digit from model")
    print("  4. Amnesiac Unlearning - Retrain model excluding the forget set")
    print("  5. Privacy Metrics - Calculate UE, RT, UL metrics")
    print("  6. Membership Inference - Evaluate privacy via MIA")
    print("  7. Visualization - Generate comprehensive graphs")
    print("\n" + "#"*70)

    clear_old_models()
    
    steps = [
        ("sisa_training.py", "SISA Training (Step 1/7)"),
        ("dp_training.py", "Differential Privacy Training (Step 2/7)"),
        ("selective_unlearning.py", "Selective Unlearning (Step 3/7)"),
        ("amnesiac_unlearning.py", "Amnesiac Unlearning (Step 4/7)"),
        ("privacy_metrics.py", "Privacy Metrics Evaluation (Step 5/7)"),
        ("membership_inference.py", "Membership Inference Attack (Step 6/7)"),
        ("comprehensive_visualization.py", "Comprehensive Visualization (Step 7/7)")
    ]
    
    results = {}
    total_start = time.time()
    
    for script, description in steps:
        success = run_script(script, description)
        results[description] = success
        
        if not success:
            print(f"\n⚠ Warning: {description} failed, but continuing with next steps...")
    
    total_elapsed = time.time() - total_start
    
    # Summary
    print("\n" + "#"*70)
    print("# PIPELINE EXECUTION SUMMARY")
    print("#"*70)
    
    for description, success in results.items():
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"{status}: {description}")
    
    all_passed = all(results.values())
    
    print("\n" + "-"*70)
    print(f"Total execution time: {total_elapsed/60:.1f} minutes ({total_elapsed:.0f} seconds)")
    print("-"*70)
    
    if all_passed:
        print("\n✓✓✓ ALL STEPS COMPLETED SUCCESSFULLY! ✓✓✓")
        print("\nGenerated outputs:")
        print("  • Models: sisa_aggregated_model.pth, unlearned_model.pth, dp_model_eps_*.pth")
        print("  • Results: sisa_results.json, dp_results.json, privacy_metrics.json")
        print("  •          unlearning_results.json, mia_results.json")
        print("  • Graphs:  sisa_results.png, dp_results.png, privacy_metrics.png")
        print("  •          mia_results.png, unlearning_results.png, overall_summary.png")
    else:
        print("\n⚠ Some steps failed. Please check the output above for details.")
    
    print("\n" + "#"*70)

if __name__ == "__main__":
    main()
