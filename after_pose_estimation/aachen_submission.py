import os

def clean_pc_aachen(input_path, output_path):
    """Remove comments, specific prefixes, and extra fields from PC_aachen.txt."""
    prefixes = [
        "day_nexus4_", "day_milestone_", "day_nexus5x_",
        "night_nexus4_", "night_milestone_", "night_nexus5x_"
    ]
    prefix_counts = {prefix: 0 for prefix in prefixes}
    total_removed = 0

    with open(input_path, "r") as infile, open(output_path, "w") as outfile:
        for line in infile:
            line = line.strip()
            if not line or line.startswith("#"):
                continue  # Skip comment lines

            parts = line.split()
            image_name = parts[0]
            qvec_tvec = parts[1:8]  # Keep only qvec(4) + tvec(3)

            # Check and remove prefix
            for prefix in prefixes:
                if image_name.startswith(prefix):
                    image_name = image_name[len(prefix):]
                    prefix_counts[prefix] += 1
                    total_removed += 1
                    break

            outfile.write(f"{image_name} {' '.join(qvec_tvec)}\n")

    # Print statistics
    print(f"Total modified entries: {total_removed}")
    for prefix, count in prefix_counts.items():
        print(f"{prefix}: {count}")

if __name__ == '__main__':
    curdir = os.getcwd()
    
    METHOD='FullfeatOri' ## Select from ['Fullfeat', 'FullfeatOri', 'OLC2D', 'FullfeatOriGC']
    input_path = curdir+f'/output/aachen/aachen/PoseAccuracy/notrefined/{METHOD}_aachen.txt'
    output_path =  curdir+f'/output/aachen/aachen/PoseAccuracy/notrefined/Aachen_eval_{METHOD}.txt'
    print('curdir:', curdir)
    print('input_path:', input_path)
    print('output_path:', output_path)
    
    
    # Process the file and clean image names
    clean_pc_aachen(input_path, output_path)
