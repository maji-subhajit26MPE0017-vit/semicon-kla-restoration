import json

with open(r'd:\Semicon\standalone_train_kla_model.ipynb', 'r', encoding='utf-8-sig') as f:
    nb = json.load(f)

def get_file_content(path):
    with open(path, 'r', encoding='utf-8-sig') as f:
        return f.read()

files_to_update = {
    'train.py': get_file_content(r'd:\Semicon\train.py'),
    'dataset.py': get_file_content(r'd:\Semicon\dataset.py'),
    'utils/losses.py': get_file_content(r'd:\Semicon\utils\losses.py'),
    'models/nafnet_layerwise.py': get_file_content(r'd:\Semicon\models\nafnet_layerwise.py'),
    'evaluate.py': get_file_content(r'd:\Semicon\evaluate.py')
}

for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = cell['source']
        if not source: continue
        first_line = source[0]
        if first_line.startswith('%%writefile'):
            filename = first_line.split()[1].strip()
            if filename in files_to_update:
                new_source = [first_line.rstrip() + '\n']
                content = files_to_update[filename]
                lines = [line + '\n' for line in content.split('\n')]
                lines[-1] = lines[-1].rstrip('\n') 
                new_source.extend(lines)
                cell['source'] = new_source
                print(f"Updated {filename} in notebook")

with open(r'd:\Semicon\standalone_train_kla_model.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)
