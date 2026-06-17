import json
import sys
import os
from pathlib import Path

def extract_quote_summary(base_path):
    """
    Reads CAPP output JSONs and returns a simplified summary for quoting.
    """
    try:
        # Resolve file paths
        f_params = Path(f"{base_path}_params.json")
        f_setups = Path(f"{base_path}_setups.json")
        f_features = Path(f"{base_path}_features.json")
        f_tools = Path(f"{base_path}_tools.json")

        if not all([f_params.exists(), f_setups.exists(), f_features.exists()]):
            return {"error": "Missing pipeline output files"}

        with open(f_params) as f: params = json.load(f)
        with open(f_setups) as f: setups = json.load(f)
        with open(f_features) as f: features = json.load(f)
        
        # Tools might be optional or structured differently in different versions
        unique_tools = []
        if f_tools.exists():
            with open(f_tools) as f: tools = json.load(f)
            unique_tools = list(set(op.get('tool_id') for op in tools.get('tools', []) if op.get('tool_id')))

        # 1. Total Machining Time
        total_time = sum(op.get('estimated_time', 0) for op in params.get('all_operations', []))

        # 2. Setup Count
        setup_count = len(setups.get('setups', []))

        # 3. Material/Geometry Data
        bbox = features.get('bounding_box', {})
        mass = features.get('mass_properties', {})
        
        summary = {
            "machining_time_seconds": round(total_time, 2),
            "setup_count": setup_count,
            "unique_tool_count": len(unique_tools),
            "volume_mm3": mass.get('volume', 0),
            "dimensions": {
                "x": bbox.get('length_x', 0),
                "y": bbox.get('length_y', 0),
                "z": bbox.get('length_z', 0)
            },
            "feature_count": len(features.get('holes_detected', [])),
            "status": "SUCCESS"
        }

        return summary

    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Usage: python extract_summary.py <base_output_path>"}))
        sys.exit(1)

    base_path = sys.argv[1]
    # Handle the case where base_path includes extension like .json (remove it)
    if base_path.endswith('.json'):
        base_path = base_path.rsplit('_', 1)[0]
    
    result = extract_quote_summary(base_path)
    print(json.dumps(result, indent=2))
