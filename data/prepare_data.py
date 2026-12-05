"""Load user-provided samples and build graphs for RBP-FAM inference."""

from __future__ import annotations

import csv
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import MMCIFParser
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.nn import radius_graph

from data.chemistry import AtomRadii
from data.featurizer import read_coords, read_pdb, load_af3_graph_features


def _normalise_sequence(value: str) -> str:
    if value is None:
        return ""
    return "".join(str(value).split()).upper()


def _normalise_column(value: str) -> str:
    return "".join(character for character in value.lower() if character.isalnum())


def _find_column(fieldnames, aliases, description):
    columns = {_normalise_column(name): name for name in fieldnames or []}
    for alias in aliases:
        if alias in columns:
            return columns[alias]
    raise ValueError(
        f"CSV is missing the {description} column. Found: {', '.join(fieldnames or [])}"
    )


def read_csv_samples(path: str | Path) -> OrderedDict:
    """Read ``ID``, ``Protein seq`` and optional ``RNA seq`` CSV columns."""
    path = Path(path)
    records = OrderedDict()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        id_column = _find_column(reader.fieldnames, ("id", "name"), "ID")
        protein_column = _find_column(
            reader.fieldnames,
            ("proteinseq", "proteinsequence", "protseq"),
            "protein sequence",
        )
        normalised_fields = {
            _normalise_column(name): name for name in reader.fieldnames or []
        }
        rna_column = next(
            (
                normalised_fields[name]
                for name in ("rnaseq", "rnasequence")
                if name in normalised_fields
            ),
            None,
        )
        for row_number, row in enumerate(reader, start=2):
            sample_id = "" if row[id_column] is None else str(row[id_column]).strip()
            protein_sequence = _normalise_sequence(row[protein_column])
            if not sample_id or not protein_sequence:
                raise ValueError(f"Empty ID or protein sequence at CSV row {row_number}")
            if sample_id in records:
                raise ValueError(f"Duplicate sample ID: {sample_id}")
            record = {"prot_seq": protein_sequence}
            if rna_column and _normalise_sequence(row[rna_column]):
                record["rna_seq"] = _normalise_sequence(row[rna_column])
            records[sample_id] = record
    if not records:
        raise ValueError(f"No inference samples found in {path}")
    return records


def read_fasta_samples(path: str | Path) -> OrderedDict:
    """Read one or more protein sequences from a FASTA file."""
    path = Path(path)
    records = OrderedDict()
    sample_id = None
    chunks = []

    def finish_record():
        if sample_id is None:
            return
        sequence = _normalise_sequence("".join(chunks))
        if not sequence:
            raise ValueError(f"Empty FASTA sequence for {sample_id}")
        if sample_id in records:
            raise ValueError(f"Duplicate sample ID: {sample_id}")
        records[sample_id] = {"prot_seq": sequence}

    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                finish_record()
                sample_id = line[1:].split()[0] if line[1:].split() else None
                if sample_id is None:
                    raise ValueError("FASTA header has no sample ID")
                chunks = []
            else:
                if sample_id is None:
                    raise ValueError("FASTA sequence appears before the first header")
                chunks.append(line)
    finish_record()
    if not records:
        raise ValueError(f"No inference samples found in {path}")
    return records


def load_inference_samples(path: str | Path) -> OrderedDict:
    """Load inference samples from CSV or protein FASTA, preserving input order."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return read_csv_samples(path)
    if suffix in {".fasta", ".fa", ".faa"}:
        return read_fasta_samples(path)
    raise ValueError(f"Unsupported input format {suffix!r}; use CSV or FASTA")


def _atoms(residue):
    coordinates = []
    radii = []
    for atom in residue.get_atoms():
        atom_type = atom.get_name()[0]
        if atom_type in AtomRadii:
            coordinates.append(atom.get_coord())
            radii.append(AtomRadii[atom_type])
    return np.asarray(coordinates), np.asarray(radii)


def _binding_residues(target_chain, other_chain):
    other_coordinates, other_radii = _atoms(other_chain)
    binding = []
    for residue in target_chain.get_residues():
        coordinates, radii = _atoms(residue)
        if not len(coordinates) or not len(other_coordinates):
            continue
        distances = np.sqrt(
            np.sum((coordinates[:, None] - other_coordinates[None]) ** 2, axis=-1)
        )
        closest = np.argmin(distances, axis=-1)
        van_der_waals_distance = (
            distances[np.arange(len(coordinates)), closest]
            - radii
            - other_radii[closest]
        )
        if np.any(van_der_waals_distance < 0.5):
            binding.append(residue.get_id())
    return set(binding)


def _interface_mask(cif_path: Path, chain_ids=("A", "B")) -> np.ndarray:
    model = MMCIFParser(QUIET=True).get_structure("inference", str(cif_path))[0]
    first, second = (model[chain_id] for chain_id in chain_ids)
    first_binding = _binding_residues(first, second)
    second_binding = _binding_residues(second, first)
    return np.asarray(
        [int(residue.get_id() in first_binding) for residue in first.get_residues()]
        + [int(residue.get_id() in second_binding) for residue in second.get_residues()],
        dtype=np.float32,
    )


class DataGenerator(Dataset):
    """Graph dataset backed only by the samples supplied for inference."""

    def __init__(self, args, records):
        self.args = args
        self.records = OrderedDict(records)
        self.ids = list(self.records)
        self.structure_root = Path(args.af3_dir) / "structs"

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        if self.args.task == "binding_site":
            return self._binding_graph(index)
        return self._affinity_graph(index)

    def _prediction_dir(self, sample_id):
        name = sample_id.lower()
        return self.structure_root / name / "predicted" / name

    def _single_embeddings(self, sample_id, length):
        path = self._prediction_dir(sample_id) / "seed-1_embeddings" / "embeddings.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing AlphaFold 3 embeddings for {sample_id}: {path}")
        with np.load(path) as values:
            embeddings = np.asarray(values["single_embeddings"][:length], dtype=np.float32)
        if embeddings.shape[0] != length:
            raise ValueError(
                f"AlphaFold 3 embedding length mismatch for {sample_id}: "
                f"{embeddings.shape[0]} != {length}"
            )
        embeddings = np.clip(embeddings, self.args.af3_min, self.args.af3_max)
        return (embeddings - self.args.af3_min) / (
            self.args.af3_max - self.args.af3_min
        )

    def _model_path(self, sample_id):
        path = self._prediction_dir(sample_id) / f"{sample_id.lower()}_model.cif"
        if not path.is_file():
            raise FileNotFoundError(f"Missing AlphaFold 3 model for {sample_id}: {path}")
        return path

    def _binding_graph(self, index):
        sample_id = self.ids[index]
        sequence = self.records[sample_id]["prot_seq"]
        embeddings = self._single_embeddings(sample_id, len(sequence))
        atom_features, rosetta_params, coordinates = read_pdb(
            str(self._model_path(sample_id)), "A"
        )
        lengths = {
            "sequence": len(sequence),
            "atom features": len(atom_features),
            "Rosetta features": len(rosetta_params),
            "coordinates": len(coordinates),
        }
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Feature length mismatch for {sample_id}: {lengths}")

        node_features = torch.cat(
            [
                torch.as_tensor(embeddings, dtype=torch.float32),
                torch.as_tensor(atom_features, dtype=torch.float32),
                torch.as_tensor(rosetta_params, dtype=torch.float32),
            ],
            dim=-1,
        )
        coordinates = torch.as_tensor(coordinates, dtype=torch.float32)
        edge_index = radius_graph(
            coordinates[:, 1],
            r=self.args.radius,
            loop=True,
            max_num_neighbors=1000,
            num_workers=self.args.cpu_num,
        )
        graph = Data(
            name=sample_id,
            X=coordinates,
            node_feat=node_features,
            edge_index=edge_index,
            sequence_id=torch.zeros(len(sequence), dtype=torch.long),
        )
        cache_path = (
            Path(self.args.save_dir)
            / "cache"
            / "af3_graph"
            / f"{sample_id}_r{self.args.radius:g}.pt"
        )
        graph.plddt, graph.edge_pae, graph.edge_contact, graph.edge_pair = (
            load_af3_graph_features(
                str(self.structure_root),
                sample_id,
                graph_length=len(sequence),
                edge_index=edge_index,
                cache_path=str(cache_path),
            )
        )
        return graph

    def _affinity_graph(self, index):
        sample_id = self.ids[index]
        record = self.records[sample_id]
        if "rna_seq" not in record:
            raise ValueError(
                f"Affinity inference requires an RNA sequence for {sample_id}; use a CSV "
                "with ID, Protein seq and RNA seq columns"
            )
        protein_length = len(record["prot_seq"])
        rna_length = len(record["rna_seq"])
        total_length = protein_length + rna_length
        embeddings = torch.as_tensor(
            self._single_embeddings(sample_id, total_length), dtype=torch.float32
        )
        model_path = self._model_path(sample_id)
        coordinates = torch.as_tensor(
            read_coords(str(model_path), ["A"], ["B"]), dtype=torch.float32
        )
        if coordinates.shape[0] != total_length:
            raise ValueError(
                f"Coordinate length mismatch for {sample_id}: "
                f"{coordinates.shape[0]} != {total_length}"
            )
        molecule_mask = torch.zeros(total_length, dtype=torch.float32)
        molecule_mask[protein_length:] = 1.0
        binding_mask = torch.as_tensor(_interface_mask(model_path), dtype=torch.float32)
        if binding_mask.shape[0] != total_length:
            raise ValueError(
                f"Interface-mask length mismatch for {sample_id}: "
                f"{binding_mask.shape[0]} != {total_length}"
            )
        node_features = torch.cat(
            [embeddings, molecule_mask[:, None], binding_mask[:, None]], dim=-1
        )
        core = coordinates[:, 1]
        rna_core = core[protein_length:]
        protein_core = core[:protein_length]
        distance_map = torch.sqrt(
            torch.sum((rna_core[:, None] - protein_core[None]) ** 2, dim=-1)
        )
        distance = torch.cat(
            [distance_map.min(dim=0).values, distance_map.min(dim=-1).values]
        )
        distance = 1 - distance / distance.max().clamp_min(1e-6) + 1e-6
        edge_index = radius_graph(
            core,
            r=self.args.radius,
            loop=True,
            max_num_neighbors=1000,
            num_workers=self.args.cpu_num,
        )
        return Data(
            name=sample_id,
            X=coordinates,
            node_feat=node_features,
            edge_index=edge_index,
            mask=distance,
        )
