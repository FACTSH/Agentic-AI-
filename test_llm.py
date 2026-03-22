#!/usr/bin/env python3
"""
Quick test script to verify LLM service is working
"""

from llm_service import LLMService
import json

def main():
    print("=" * 80)
    print("LLM SERVICE TEST")
    print("=" * 80)
    
    # Initialize service
    print("\n1. Initializing LLM service...")
    llm = LLMService()
    
    # Check status
    print("\n2. Service status:")
    status = llm.get_status()
    for key, value in status.items():
        print(f"   {key}: {value}")
    
    # Health check
    print("\n3. Health check:")
    is_healthy, message = llm.health_check()
    print(f"   {'✓' if is_healthy else '✗'} {message}")
    
    if not is_healthy:
        print("\n⚠️  LLM service is not healthy. Check your API key and network connection.")
        return
    
    # Test simple assessment
    print("\n4. Testing patient assessment...")
    test_vitals = {
        'HR': 95,
        'BP_systolic': 145,
        'BP_diastolic': 90,
        'SpO2': 96,
        'Temperature': 98.6,
        'MAP': 108
    }
    
    test_labs = {
        'Creatinine': 1.2,
        'BUN': 22,
        'Sodium': 140,
        'Potassium': 4.1
    }
    
    success, result = llm.assess_patient_situation(
        vitals=test_vitals,
        labs=test_labs,
        comorbidities=['Hypertension'],
        age=65
    )
    
    if success:
        print("   ✓ Assessment successful!")
        print(f"   Severity: {result.get('severity', 'N/A')}")
        print(f"   Confidence: {result.get('overall_confidence', 'N/A')}")
        print(f"   Concerns: {len(result.get('concerns', []))}")
        if result.get('concerns'):
            for concern in result['concerns'][:3]:
                print(f"      - {concern.get('type', 'N/A')} ({concern.get('severity', 'N/A')})")
    else:
        print("   ✗ Assessment failed")
    
    # Final stats
    print("\n5. Final statistics:")
    usage = llm.get_token_usage()
    print(f"   Total calls: {usage['calls']}")
    print(f"   Total tokens: {usage['total_tokens']}")
    print(f"   Total errors: {usage['errors']}")
    
    print("\n" + "=" * 80)
    print("TEST COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()
