#! /bin/bash
# 
eval "$(conda shell.bash hook)"

conda activate af3_2

python alphafold3.py --task binding_site --input example_inputs/9natcom.fasta
python alphafold3.py --task affinity --input example_inputs/9natcom.csv

conda deactivate

conda activate RBP-FAM

python inference.py --task binding_site --input example_inputs/9natcom.fasta --save_dir results/binding

python inference.py --task affinity --input example_inputs/9natcom.csv --save_dir results/affinity