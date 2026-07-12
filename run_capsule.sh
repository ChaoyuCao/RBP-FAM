#! /bin/bash
# 
eval "$(conda shell.bash hook)"

python inference.py --task binding_site --input example_inputs/9natcom.fasta --save_dir results/binding --device cpu --save_dir ./results/binding/example
python binding_viewer.py --save_dir results/binding/example --task_info results/binding/example/binding_site_task_info.csv --no-open
python inference.py --task affinity --input example_inputs/9natcom.csv --save_dir results/affinity --device cpu --save_dir ./results/affinity/example