"""Command-line options for inference on user-provided samples."""

from argparse import ArgumentParser

from config import AffinityModelConfigs, BindingModelConfigs


def parse_args():
    parser = ArgumentParser(description="Run five-fold RBP-FAM inference")
    parser.add_argument(
        "--task",
        choices=("binding_site", "affinity"),
        default="affinity",
    )
    parser.add_argument("--input", required=True, help="Input CSV or FASTA file")
    parser.add_argument("--save_dir", default="./results")
    parser.add_argument("--af3_dir", default="./AF3_pred")
    parser.add_argument("--weights_dir", default="./weights")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu_num", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--af3_min", type=float, default=-500.0)
    parser.add_argument("--af3_max", type=float, default=500.0)
    parser.add_argument("--shift", type=float, default=-15.0)
    parser.add_argument("--scale", type=float, default=10.0)
    parser.add_argument("--evaluation", action='store_true')
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()
    model_configs = (
        BindingModelConfigs
        if args.task == "binding_site"
        else AffinityModelConfigs
    )
    for name, value in model_configs.items():
        if not hasattr(args, name):
            setattr(args, name, value)
    if not hasattr(args, "radius"):
        args.radius = 15.0
    return args
