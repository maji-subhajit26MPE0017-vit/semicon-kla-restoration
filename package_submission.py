import os
import zipfile

def create_submission_zip():
    zip_name = "SEMICON_Submission_SSTP_Crusaders_V2.zip"
    
    # Check if checkpoint exists
    if not os.path.exists(os.path.join("checkpoints", "nafnet_layerwise_best.pth")):
        print("[WARNING] checkpoints/nafnet_layerwise_best.pth not found!")
        print("Please download it from Colab and place it in the checkpoints folder before zipping.")
        return
        
    print(f"Creating {zip_name}...")
    
    # Exclude these directories/files to keep the zip clean and small
    exclude_dirs = {'.git', '__pycache__', 'dataset', '.ipynb_checkpoints', 'predictions', 'tmp', '.gemini', 'data', 'sample_data'}
    exclude_exts = {'.zip'}
    exclude_files = {'nb_args.txt', 'nb_run.txt', 'test_nan.py'}
    
    with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk('.'):
            # Modify dirs in-place to skip excluded directories
            dirs[:] = [d for d in dirs if d not in exclude_dirs]
            
            for file in files:
                if any(file.endswith(ext) for ext in exclude_exts) or file in exclude_files:
                    continue
                    
                file_path = os.path.join(root, file)
                # Store the file in the zip with its relative path
                arcname = os.path.relpath(file_path, '.')
                print(f"Adding: {arcname}")
                zipf.write(file_path, arcname)
                
    print(f"\n[SUCCESS] Successfully created {zip_name} ({os.path.getsize(zip_name) / (1024*1024):.2f} MB)")
    print("This is ready for the Hackathon submission!")

if __name__ == '__main__':
    create_submission_zip()
