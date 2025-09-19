import os
import argparse
import json
import pickle

import torch

from torch.utils.data import DataLoader, random_split
from torch.optim import SGD, Adam

from data_loaders.assist2009 import ASSIST2009
from data_loaders.assist2015 import ASSIST2015
from data_loaders.assist2019 import ASSIST2019
from data_loaders.algebra2005 import Algebra2005
from data_loaders.statics2011 import Statics2011

# Import both original and enhanced models
from models.dkt import DKT
from models.dkt_plus import DKTPlus
from models.dkvmn import DKVMN
from models.sakt import SAKT, EnhancedSAKT
from models.gkt import PAM, MHA
from models.utils import collate_fn


def main(model_name, dataset_name, use_features=False):
    if not os.path.isdir("ckpts"):
        os.mkdir("ckpts")

    ckpt_path = os.path.join("ckpts", model_name)
    if not os.path.isdir(ckpt_path):
        os.mkdir(ckpt_path)

    ckpt_path = os.path.join(ckpt_path, dataset_name)
    if not os.path.isdir(ckpt_path):
        os.mkdir(ckpt_path)

    # Add feature suffix to path if using features
    if use_features:
        ckpt_path = os.path.join(ckpt_path, "with_features")
        if not os.path.isdir(ckpt_path):
            os.mkdir(ckpt_path)

    with open("config.json") as f:
        config = json.load(f)
        model_config = config[model_name]
        train_config = config["train_config"]

    batch_size = train_config["batch_size"]
    num_epochs = train_config["num_epochs"]
    train_ratio = train_config["train_ratio"]
    learning_rate = train_config["learning_rate"]
    optimizer = train_config["optimizer"]  # can be [sgd, adam]
    seq_len = train_config["seq_len"]

    if dataset_name == "ASSIST2009":
        dataset = ASSIST2009(seq_len)
    elif dataset_name == "ASSIST2015":
        dataset = ASSIST2015(seq_len, use_features=use_features)
    elif dataset_name == "ASSIST2019":
        # Enhanced ASSIST2019 with feature support
        dataset = ASSIST2019(seq_len, use_features=use_features)
    elif dataset_name == "Algebra2005":
        dataset = Algebra2005(seq_len)
    elif dataset_name == "Statics2011":
        dataset = Statics2011(seq_len)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Save configuration
    with open(os.path.join(ckpt_path, "model_config.json"), "w") as f:
        json.dump(model_config, f, indent=4)
    with open(os.path.join(ckpt_path, "train_config.json"), "w") as f:
        train_config_to_save = train_config.copy()
        train_config_to_save["use_features"] = use_features
        json.dump(train_config_to_save, f, indent=4)

    # Initialize model
    if model_name == "dkt":
        model = DKT(dataset.num_q, **model_config).to(device)
    elif model_name == "dkt+":
        model = DKTPlus(dataset.num_q, **model_config).to(device)
    elif model_name == "dkvmn":
        model = DKVMN(dataset.num_q, **model_config).to(device)
    elif model_name == "sakt":
        if use_features and hasattr(dataset, 'temporal_dim') and hasattr(dataset, 'attempt_dim'):
            # Use enhanced SAKT with features
            print("Using Enhanced SAKT with temporal and attempt features")
            model = EnhancedSAKT(
                dataset.num_q,
                temporal_dim=dataset.temporal_dim,
                attempt_dim=dataset.attempt_dim,
                use_features=True,
                **model_config
            ).to(device)
        else:
            # Use original SAKT
            print("Using original SAKT without additional features")
            model = SAKT(dataset.num_q, **model_config).to(device)
    elif model_name == "gkt":
        if model_config["method"] == "PAM":
            model = PAM(dataset.num_q, **model_config).to(device)
        elif model_config["method"] == "MHA":
            model = MHA(dataset.num_q, **model_config).to(device)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    print(f"Model: {model.__class__.__name__}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Split dataset
    train_size = int(len(dataset) * train_ratio)
    test_size = len(dataset) - train_size

    # Check for existing split indices
    train_indices_path = os.path.join(dataset.dataset_dir, "train_indices.pkl")
    test_indices_path = os.path.join(dataset.dataset_dir, "test_indices.pkl")

    if os.path.exists(train_indices_path) and os.path.exists(test_indices_path):
        # Load existing split
        print("Loading existing train/test split...")
        with open(train_indices_path, "rb") as f:
            train_indices = pickle.load(f)
        with open(test_indices_path, "rb") as f:
            test_indices = pickle.load(f)

        train_dataset = torch.utils.data.Subset(dataset, train_indices)
        test_dataset = torch.utils.data.Subset(dataset, test_indices)
    else:
        # Create new split
        print("Creating new train/test split...")
        train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

        # Save split indices
        with open(train_indices_path, "wb") as f:
            pickle.dump(train_dataset.indices, f)
        with open(test_indices_path, "wb") as f:
            pickle.dump(test_dataset.indices, f)

    print(f"Train size: {len(train_dataset)}, Test size: {len(test_dataset)}")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2 if device == "cuda" else 0
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=test_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2 if device == "cuda" else 0
    )

    # Initialize optimizer
    if optimizer == "sgd":
        opt = SGD(model.parameters(), learning_rate, momentum=0.9, weight_decay=1e-5)
    elif optimizer == "adam":
        opt = Adam(model.parameters(), learning_rate, weight_decay=1e-5)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer}")

    print(f"Optimizer: {opt.__class__.__name__}")
    print(f"Learning rate: {learning_rate}")
    print(f"Starting training for {num_epochs} epochs...")

    # Training
    aucs, loss_means = model.train_model(
        train_loader, test_loader, num_epochs, opt, ckpt_path
    )

    # Save training results
    with open(os.path.join(ckpt_path, "aucs.pkl"), "wb") as f:
        pickle.dump(aucs, f)
    with open(os.path.join(ckpt_path, "loss_means.pkl"), "wb") as f:
        pickle.dump(loss_means, f)

    print(f"Training completed! Best AUC: {max(aucs):.4f}")
    print(f"Results saved to: {ckpt_path}")

    return aucs, loss_means


def print_feature_analysis(dataset):
    """Print analysis of features in the dataset"""
    if hasattr(dataset, 'temporal_seqs') and hasattr(dataset, 'attempt_seqs'):
        print("\n=== Feature Analysis ===")

        # Temporal features analysis
        if dataset.temporal_seqs:
            temporal_sample = dataset.temporal_seqs[0]
            print(f"Temporal features shape: {temporal_sample.shape}")
            print(f"Temporal features sample (first 3 timesteps):")
            for i in range(min(3, len(temporal_sample))):
                print(f"  Step {i}: {temporal_sample[i]}")

        # Attempt features analysis
        if dataset.attempt_seqs:
            attempt_sample = dataset.attempt_seqs[0]
            print(f"Attempt features shape: {attempt_sample.shape}")
            print(f"Attempt features sample (first 3 timesteps):")
            for i in range(min(3, len(attempt_sample))):
                print(f"  Step {i}: {attempt_sample[i]}")

        print("========================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train knowledge tracing models')
    parser.add_argument(
        "--model_name",
        type=str,
        default="sakt",
        help="The name of the model to train. "
             "Options: [dkt, dkt+, dkvmn, sakt, gkt]. "
             "Default: sakt"
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="ASSIST2015",
        help="The name of the dataset to use in training. "
             "Options: [ASSIST2009, ASSIST2015, ASSIST2019, Algebra2005, Statics2011]. "
             "Default: ASSIST2015"
    )
    parser.add_argument(
        "--use_features",
        action="store_true",
        help="Whether to use additional temporal and attempt features. "
             "Currently only supported for ASSIST2019 dataset."
    )
    parser.add_argument(
        "--analyze_features",
        action="store_true",
        help="Print analysis of features in the dataset before training"
    )

    args = parser.parse_args()

    # Validate arguments
    if args.use_features and args.dataset_name != "ASSIST2019":
        print("Warning: --use_features is currently only supported for ASSIST2019 dataset.")
        print("Continuing with basic features only.")
        args.use_features = False

    if args.use_features and args.model_name != "sakt":
        print("Warning: --use_features is currently only supported for SAKT model.")
        print("Continuing with basic features only.")
        args.use_features = False

    print(f"Configuration:")
    print(f"  Model: {args.model_name}")
    print(f"  Dataset: {args.dataset_name}")
    print(f"  Use features: {args.use_features}")

    # Run training
    try:
        aucs, loss_means = main(args.model_name, args.dataset_name, args.use_features)

        # Print summary
        print("\n=== Training Summary ===")
        print(f"Final AUC: {aucs[-1]:.4f}")
        print(f"Best AUC: {max(aucs):.4f}")
        print(f"Final Loss: {loss_means[-1]:.4f}")

    except Exception as e:
        print(f"Training failed with error: {e}")
        raise
