from argparse import ArgumentParser

BindingModelConfigs = {
    "device": "cuda:0",
    "cutoff": 1024,
    "d_esm2": 1280,
    "af3_max": 500,
    "af3_min": -500,
    "radius": 18.0,
    "node_feature_names": [
      "prot_repr",
      "atom_features",
      "rosetta_params"
    ],
    "edge_input_dim": 450,
    "hidden_dim": 64,
    "num_layers": 2,
    "augment_eps": 0.1,
    "dropout": 0.2,
    "out_dim": 2,
    "pool": None,
    "af3_dim": 384,
    "pair_dim": 128,
    "node_geo_features": [
      "node_angles",
      "node_dist",
      "node_direction"
    ],
    "edge_geo_features": [
      "pos_embeddings",
      "edge_orientation",
      "edge_dist",
      "edge_direction"
    ],
    "no_pair_edge": False,
    "no_pair_repr": False,
    "no_conf_attn": False,
    "seed": 2025,
    "num_epochs": 30,
    "lr": 0.0005,
    "alpha": 0.625,
    "gamma": 0.5,
    "use_pair_edge": True,
    "use_pair_repr": True,
    "use_conf_attn": True,
    "both": False,
    "node_input_dim": 580,
    "eval_bt": 0.5, 
    "deploy_bt": 0.204  # Youden's J Statistic on val set
  }


AffinityModelConfigs = {
    'node_input_dim': 570,
    'edge_input_dim': 450,
    'hidden_dim': 64,
    'num_layers': 1,
    'dropout': 0.4,
    'out_dim': 1,
    'pool': 'attn'
}