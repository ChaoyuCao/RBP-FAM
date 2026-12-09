# RBP-FAM

RBP-FAM predicts RNA-binding protein binding sites and binding affinities using AlphaFold 3-derived representations and graph neural networks (GNNs).

This repository contains the code provided for review and revision. To reduce computational cost and runtime, the Capsule includes precomputed AlphaFold 3 representations. Representations for all proteins analyzed in the paper will be deposited on Zenodo before publication.

## Installation

We recommend creating two independent Conda environments:

- `af3` for running AlphaFold 3
- `RBP-FAM` for running RBP-FAM inference

### AlphaFold 3

Install AlphaFold 3 by following the [official AlphaFold 3 installation instructions](https://github.com/google-deepmind/alphafold3).

### RBP-FAM

Install the core dependencies:

```bash
pip install numpy==2.4.0 torch==2.5.1 pandas==2.3.3 scipy==1.16.3 tqdm==4.67.1 biopython==1.86
```

Install the PyTorch Geometric extensions and PyTorch Geometric:

```bash
pip install torch-scatter==2.1.2+pt25cu124 torch-sparse==0.6.18+pt25cu124 torch-cluster==1.6.3+pt25cu124 torch-spline-conv==1.2.2+pt25cu124 -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
pip install torch-geometric==2.6.1
```

## Inference

To run inference in the Capsule or with the included example inputs and precomputed AlphaFold 3 representations, execute:

```bash
bash run.sh
```

To generate AlphaFold 3 representations before running inference, use the following workflow:

```bash
eval "$(conda shell.bash hook)"

conda activate af3

python alphafold3.py --task binding_site --input example_inputs/9natcom.fasta
python alphafold3.py --task affinity --input example_inputs/9natcom.csv

conda deactivate
conda activate RBP-FAM

python inference.py --task binding_site --input example_inputs/9natcom.fasta --save_dir results/binding
python inference.py --task affinity --input example_inputs/9natcom.csv --save_dir results/affinity
```

The binding-site task accepts a protein FASTA file. The affinity task accepts a CSV file containing the columns `ID`, `Protein seq`, and `RNA seq`.

## Outputs

### Binding-site prediction

Binding-site predictions are written to a FASTA file in the following format:

```text
>sample_id
protein_sequence
binding_residues
```

In the `binding_residues` line, `0` denotes a non-binding residue and `1` denotes a binding residue.

An HTML viewer can be generated from the binding-site output with:

```bash
python binding_viewer.py --save_dir results/binding/example --task_info results/binding/example/binding_site_task_info.csv --no-open
```

### Binding-affinity prediction

Binding-affinity predictions are written to a CSV file.

## Citation

If you find RBP-FAM useful in your research, please cite:

> Cao, C., Du, J., Li, Z., Zhang, H., Yao, C., Li, A., Li, B., Xu, X., Xu, F., Wen, T., & You, M. (2026). RBP-FAM: Sequence-Input Functional Annotation of RNA-Binding Proteins Using Graph Neural Networks and AlphaFold3-Derived Representations. *Bioinformatics*, btag922. https://doi.org/10.1093/bioinformatics/btag922

### BibTeX

```bibtex
@article{cao2026rbpfam,
  title   = {{RBP-FAM}: Sequence-Input Functional Annotation of {RNA}-Binding Proteins Using Graph Neural Networks and {AlphaFold3}-Derived Representations},
  author  = {Cao, Chaoyu and Du, Jinpei and Li, Zedong and Zhang, Haoqing and Yao, Chunyan and Li, Ang and Li, Bin and Xu, Xiayu and Xu, Feng and Wen, Ting and You, Minli},
  journal = {Bioinformatics},
  pages   = {btag922},
  year    = {2026},
  month   = {12},
  issn    = {1367-4811},
  doi     = {10.1093/bioinformatics/btag922},
  url     = {https://doi.org/10.1093/bioinformatics/btag922}
}
```
