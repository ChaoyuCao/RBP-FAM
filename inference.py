"""Five-fold RBP-FAM inference for CSV and FASTA inputs."""

from __future__ import annotations

import csv
import math
import pickle
import random
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import tqdm
from torch_geometric.loader import DataLoader

from data.prepare_data import DataGenerator, load_inference_samples
from inference_parsing import parse_args
from modules.affinity_GNN import build_model as build_affinity_model
from modules.binding_GNN import build_model as build_binding_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_checkpoint(model, path, device):
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device)
    for key in ("state_dict", "model_state_dict"):
        if isinstance(state, dict) and key in state:
            state = state[key]
            break
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key)[7:]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def binding_model_inputs(batch):
    return {
        "X": batch.X,
        "h_V": batch.node_feat,
        "edge_index": batch.edge_index,
        "batch_id": batch.batch,
        "sequence_id": batch.sequence_id,
        "plddt": batch.plddt,
        "edge_pae": batch.edge_pae,
        "edge_contact": batch.edge_contact,
        "edge_pair": batch.edge_pair,
    }


def _batch_names(batch):
    return list(batch.name) if isinstance(batch.name, (list, tuple)) else [batch.name]


def infer_binding_fold(model, loader, device):
    predictions = OrderedDict()
    attentions = OrderedDict()
    model.eval()
    with torch.inference_mode():
        for batch in tqdm.tqdm(loader, unit="batch"):
            batch = batch.to(device)
            probabilities = torch.softmax(model(**binding_model_inputs(batch)), dim=-1)[:, 1]
            attention_edge_index, attention_weights = (
                model.Graph_encoder.layers[-1].saving_attn
            )
            for graph_index, sample_id in enumerate(_batch_names(batch)):
                node_selector = batch.batch == graph_index
                predictions[sample_id] = (
                    probabilities[node_selector].detach().cpu().numpy()
                )
                edge_selector = batch.batch[attention_edge_index[0]] == graph_index
                attentions[sample_id] = {
                    "edge_index": (
                        attention_edge_index[:, edge_selector] - batch.ptr[graph_index]
                    ).detach().cpu(),
                    "weights": attention_weights[edge_selector].detach().cpu(),
                }
    return predictions, attentions


def infer_affinity_fold(model, loader, device):
    predictions = OrderedDict()
    attentions = OrderedDict()
    model.eval()
    with torch.inference_mode():
        for batch in tqdm.tqdm(loader, unit="batch"):
            batch = batch.to(device)
            values = model(
                batch.X,
                batch.node_feat,
                batch.edge_index,
                batch.batch,
                batch.mask,
            ).reshape(-1)
            attention_weights = model.pooling_layer.saving_attn
            for graph_index, sample_id in enumerate(_batch_names(batch)):
                predictions[sample_id] = float(values[graph_index].detach().cpu())
                attentions[sample_id] = attention_weights[
                    batch.batch == graph_index
                ].detach().cpu()
    return predictions, attentions


def delta_g_to_kd(delta_g, temperature=298.0):
    gas_constant_kcal = 0.001987
    return math.exp(delta_g / (gas_constant_kcal * temperature)) / 1e-9


def binding_cif_path(args, sample_id):
    name = sample_id.lower()
    return (
        Path(args.af3_dir)
        / "structs"
        / name
        / "predicted"
        / name
        / f"{name}_model.cif"
    )


def write_results(args, records, fold_predictions, fold_attentions):
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if args.task == "binding_site":
        for sample_id, record in records.items():
            probabilities = np.mean(
                [fold[sample_id] for fold in fold_predictions], axis=0
            )
            record["probs"] = probabilities.astype(float).tolist()
            if args.evaluation:
                record["binary"] = (probabilities >= 0.5).astype(int).tolist()
            else:
                record["binary"] = (probabilities >= 0.204).astype(int).tolist()
        output_path = save_dir / "binding_site_results.pkl"
        with output_path.open("wb") as handle:
            pickle.dump(records, handle)
        fasta_path = save_dir / "binding_site_results.fasta"
        with fasta_path.open("w", encoding="utf-8") as handle:
            for sample_id, record in records.items():
                binary = "".join(str(value) for value in record["binary"])
                cif_path = binding_cif_path(args, sample_id)
                handle.write(
                    f">{sample_id}\t{cif_path}\n{record['prot_seq']}\n{binary}\n"
                )
        task_info_path = save_dir / "binding_site_task_info.csv"
        with task_info_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["protein_id", "fasta_filepath", "cif_filepath"])
            for sample_id in records:
                writer.writerow([sample_id, fasta_path, binding_cif_path(args, sample_id)])
    else:
        output_path = save_dir / "affinity_results.csv"
        rows = [["ID", "delta G", "Kd (nM)"]]
        for sample_id, record in records.items():
            normalised = float(
                np.mean([fold[sample_id] for fold in fold_predictions])
            )
            delta_g = normalised * args.scale + args.shift
            kd = delta_g_to_kd(delta_g)
            record["delta_G"] = delta_g
            record["Kd (nM)"] = kd
            rows.append([sample_id, delta_g, kd])
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows(rows)
    torch.save(fold_attentions, save_dir / f"{args.task}_attns.pt")
    return output_path


def main():
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested {args.device}, but CUDA is unavailable; pass --device cpu "
            "or run on a CUDA host"
        )
    set_seed(args.seed)
    records = load_inference_samples(args.input)
    if args.task == "affinity" and any("rna_seq" not in item for item in records.values()):
        raise ValueError(
            "Affinity inference requires CSV input with ID, Protein seq and RNA seq columns"
        )

    dataset = DataGenerator(args, records)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    build_model = (
        build_binding_model if args.task == "binding_site" else build_affinity_model
    )
    inference_function = (
        infer_binding_fold if args.task == "binding_site" else infer_affinity_fold
    )
    fold_predictions = []
    fold_attentions = {}
    for fold_index in range(5):
        checkpoint = Path(args.weights_dir) / args.task / f"fold_{fold_index}.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        print(f"Fold {fold_index + 1}/5: {checkpoint}", flush=True)
        model = build_model(args)
        load_checkpoint(model, checkpoint, args.device)
        model.to(args.device)
        predictions, attentions = inference_function(model, loader, args.device)
        fold_predictions.append(predictions)
        fold_attentions[fold_index + 1] = attentions

    output_path = write_results(
        args, records, fold_predictions, fold_attentions
    )
    print(f"Saved predictions to {output_path}")


if __name__ == "__main__":
    main()
